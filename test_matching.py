import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import build
import matching as m


class MatchingTests(unittest.TestCase):
    def test_pilot_and_prior(self):
        rows = list(m.pilot({"Only": (0.0, 1.0)}, 1, 100))
        model = m.fit(rows)
        self.assertEqual(model["Only"].counts, ((0, 100), (100, 100)))
        self.assertAlmostEqual(model["Only"].plain, 1/120)
        self.assertAlmostEqual(model["Only"].offered, 101/120)
        self.assertEqual(rows, list(m.pilot({"Only": (0.0, 1.0)}, 1, 100)))

    def test_sparse_and_unhelpful_funds(self):
        self.assertEqual(m.fit([("A", True, True)] * 300), {})
        self.assertEqual(m.select(m.fit(m.pilot({"A": (1.0, 0.0)}, 3))), ())
        self.assertEqual(m.select({}), ())

    def test_ranking_differs_from_conversion(self):
        model = {"A": m.Estimate(.01, .05, ()), "B": m.Estimate(.14, .15, ())}
        self.assertEqual(m.select(model, limit=1), ("A",))
        self.assertEqual(m.select(model, "offered", 1), ("B",))

    def test_budget_and_failed_gifts(self):
        visits = [("A", False, False), ("A", False, True), ("A", True, True)]
        self.assertEqual(m.replay(visits, ("A",), 19), (20, 10))
        self.assertEqual(m.replay(visits, ("A",), 0), (10, 0))
        self.assertEqual(m.replay(visits, ("B",)), (10, 0))
        for bad in (-1, 1.1, True):
            with self.assertRaises(ValueError):
                m.replay(visits, (), bad)

    def test_release_boundary(self):
        stream = [("A", False, True)] * 801
        self.assertEqual(m.replay(stream[:800], (), release_after=800), (0, 0))
        self.assertEqual(m.replay(stream, (), release_after=800), (10, 10))

    def test_holdout_and_cap(self):
        model = m.fit(m.pilot(m.RATES, m.TRAIN_SEED))
        report = m.evaluate(model, months=10, budget=33)
        self.assertEqual(report, m.evaluate(model, months=10, budget=33))
        for case in report.values():
            for row in case.values():
                self.assertLessEqual(row["max_sponsor_rm"], 30)
        for row in report["no_effect"].values():
            self.assertEqual(row["donor_delta_vs_first_come_rm_and_95pct_mc_interval"], [0, 0, 0])

    def test_pacing_order_and_zero_evidence(self):
        model = m.fit(m.pilot(m.RATES, m.TRAIN_SEED))
        schedule = m.release_schedule(model)
        self.assertEqual(len(schedule), 21)
        self.assertEqual(schedule[0], 1001)
        self.assertEqual(schedule[20], 489)
        self.assertEqual(schedule, sorted(schedule, reverse=True))
        self.assertEqual(m.release_schedule({}, 25), [1001, 1, 1])
        for bad in [True, -3, 5.2]:
            with self.assertRaises(ValueError):
                m.release_schedule(model, bad)

    def test_protect_first_match_and_allow_priority_extras(self):
        a, b, *others = m.RATES
        # Seven slots. The priority fund can spend two but cannot take the last five.
        visits = [(a, True, True)]*3 + [(b, True, True)]*2
        visits += [(f, True, True) for f in others]
        donor, sponsor, matches = m.campaign(visits, (a,), 73, "shared", [999]*8)
        self.assertEqual((donor, sponsor), (90, 70))
        self.assertEqual(matches, {a: 2, b: 1, **{f: 1 for f in others}})

    def test_paced_release_stays_open_after_spend(self):
        name = next(iter(m.RATES))
        visits = [(name, False, True)] * 4
        # After opening at visit 3, visit 4 must match even though the next cutoff is 9.
        schedule = [1001, 9, 3]
        self.assertEqual(m.campaign(visits[:2], (), 20, "paced", schedule)[:2], (0, 0))
        self.assertEqual(m.campaign(visits, (), 20, "paced", schedule)[:2], (20, 20))

    def test_declined_gift_does_not_consume_reservation(self):
        name = next(iter(m.RATES))
        visits = [(name, False, False), (name, False, True), (name, False, True)]
        self.assertEqual(m.campaign(visits, ("Vaccinations","Foster supplies"), 200, "shared", [999]*21)[:2], (10, 10))
        self.assertEqual(m.campaign(visits, (), 0, "shared", [1001])[:2], (0, 0))
        with self.assertRaises(ValueError):
            m.campaign(visits, (), 200, "shared")
        with self.assertRaises(ValueError):
            m.campaign(visits, (), 200, "mystery")

    def test_counts_are_sufficient_and_checked(self):
        fitted = m.fit(m.pilot(m.RATES, m.TRAIN_SEED))
        self.assertEqual(fitted, m.fit_counts({f: e.counts for f,e in fitted.items()}))
        self.assertEqual(m.priorities(fitted), ("Foster supplies", "Vaccinations"))
        for bad in (-1, 2001, True, 1.5):
            with self.assertRaises(ValueError):
                m.fit_counts({"A": ((0, 2000), (bad, 2000))})

    def test_weak_evidence_and_single_outlier(self):
        weak = {f: ((10, 200), (11, 200)) for f in m.RATES}
        self.assertEqual(m.priorities(m.fit_counts(weak)), ())
        weak["Vaccinations"] = ((0, 200), (100, 200))
        self.assertEqual(m.priorities(m.fit_counts(weak)), ())
        weak["Foster supplies"] = ((0, 200), (100, 200))
        self.assertEqual(m.priorities(m.fit_counts(weak)), ("Foster supplies", "Vaccinations"))

    def test_protected_fallback_shares_extras(self):
        stream = [("Food pantry", True, True)]*5
        for rule in ("shared", "broad"):
            self.assertEqual(m.campaign(stream, (), 70, rule, [900]*8)[:2], (50,20))

    def test_costs_use_unrounded_means(self):
        row = dict(donor_sum=70, sponsor_sum=20, months=3)
        self.assertEqual(m.economics(row), dict(gross=30.0, fees=3.03, net=26.97))
        self.assertEqual(m.economics(row, 10, 0, 0)["net"], 20.0)
        with self.assertRaises(ValueError):
            m.economics(row, percentage=101)

    def test_refits_and_controls(self):
        study = m.stress_test(5, (200,), (100, 200))
        self.assertEqual(study, m.stress_test(5, (200,), (100, 200)))
        results = study["results"]["200"]
        self.assertLessEqual(sum(results["times_selected"].values()), 10)
        self.assertEqual(sum(m.TRAFFIC.values()), 100)
        self.assertNotEqual(study["month_seed"], m.MONTH_SEED)
        for scenario, pools in results["scenarios"].items():
            for cap, rules in pools.items():
                self.assertEqual(set(rules), set(m.POLICIES))
                for name, row in rules.items():
                    self.assertLessEqual(row["max_sponsor"], int(cap))
                    self.assertAlmostEqual(row["donor"] + row["sponsor"], row["gross"])
                    self.assertAlmostEqual(sum(row["by_fund"].values()) * m.GIFT,
                                           row["sponsor"])
                    if scenario == "no_effect":
                        self.assertEqual(row["donor_vs_first"], [0, 0, 0])
                    if name == "broad":
                        self.assertEqual(row["vs_broad"], [0,0,0])
                    self.assertTrue(0 <= row["all_six"] <= 5)
                    if name == "none":
                        self.assertEqual(row["sponsor"], 0)

    def test_offline_build_and_notebook(self):
        # Execute only our own generated Python, in cell order, with fresh globals.
        with tempfile.TemporaryDirectory() as tmp, patch.object(build, "OUT", Path(tmp)), \
                contextlib.redirect_stdout(io.StringIO()):
            build.build()
            saved = json.loads((build.OUT / "results.json").read_text())
            demo = (build.OUT / "demo.html").read_text()
            policy = json.loads(demo.split("const model = ", 1)[1].split(";\n", 1)[0])
            self.assertEqual(policy["early"], saved["selected"])
            self.assertEqual(policy["budget"], saved["sponsor_cap_rm"])
            self.assertEqual(policy["release_after"], saved["release_after"])
            self.assertNotIn("https://", demo)
            self.assertNotIn("__ART__", demo)
            self.assertEqual(policy["study"], saved["validation"])
            self.assertEqual(policy["schedule"], m.release_schedule(m.fit(m.pilot(m.RATES, m.TRAIN_SEED))))
            nb = json.loads((build.OUT / "analysis.ipynb").read_text())
            self.assertEqual(nb["nbformat"], 4)
            self.assertEqual(len({c["id"] for c in nb["cells"]}), len(nb["cells"]))
            env = {"__name__": "__main__"}
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    exec(compile("".join(cell["source"]), cell["id"], "exec"), env)
            self.assertEqual(env["exploratory"], saved["exploratory"])
            self.assertEqual(env["report"], saved["confirmation"])
            for name in ("discovery", "validation"):
                self.assertEqual(json.loads(json.dumps(env[name])), saved[name])
            self.assertNotEqual(saved["discovery"]["month_seed"], saved["validation"]["month_seed"])


if __name__ == "__main__":
    unittest.main()
