"""Generate the offline demo, full audit trail and independent Kaggle notebook."""
from base64 import b64encode
from dataclasses import asdict
import json
from pathlib import Path
import matching as m

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def notebook():
    cells = []

    def add(kind, text):
        cell = dict(cell_type=kind, id=f"match-{len(cells)}", metadata={},
                    source=text.strip().splitlines(keepends=True))
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    def md(text):
        add("markdown", text)

    def code(text):
        add("code", text)

    md("""# Shelter Match · Which gifts should a sponsor match?

A rescue shelter can match 20 gifts of RM10 across six funds. **Should it just match the first 20?**
We test a different allocation while holding sponsor dollars fixed and tracking who misses out.

**Result under stable synthetic assumptions** · RM33.57 more gross per 1,000 visits than first come.
All six funds received a match in 300 of 300 months, versus 249 of 300 for first come.
**Failure case** · If offers discourage giving to the two most responsive funds from training,
the difference reverses to −RM22.30. A real shelter would need a controlled trial.

[Try the demo](https://mauricechartee.github.io/kaggle-petfinder-ai-fur-good/) · [Source code](https://github.com/MauriceChartee/kaggle-petfinder-ai-fur-good)\n\nRun all cells in order on CPU. No network, external data files, packages for modeling or credentials
are required. The optional charts use the notebook's own display system. All transactions and all
shelter behavior are simulated. A published direct-mail result is used only for one sensitivity check.""")
    source = (HERE / "matching.py").read_text()
    start = source.index("def visits(")
    final = source.index("# Separate from the original")
    md("""## 1 · Learn from an offer experiment

Each of six funds gets a balanced random assignment of offers. Only the assigned outcome reaches
the model. The simulator uses a Bernoulli outcome with invented fund-level rates shown below.
One visit corresponds to one active user and a successful gift is RM10.

With **k** donations in **n** trials, a Beta(1,19) prior gives a posterior mean of
**(k + 1) / (n + 20)**. This adds 20 prior observations centered on 5%, reducing extreme estimates.
The posterior mean minimizes expected squared error. The two arms have independent priors.

If the rates with and without matching are p₁ and p₀, an offer generates p₁ − p₀ expected
extra gifts and consumes p₁ expected matches. Rank by **(p₁ − p₀) / p₁** for a fixed gift size.
This is a fund-level score. It never labels an individual donation as incremental.""")
    code(source[:start])
    code("""model = fit(pilot(RATES, TRAIN_SEED))
print("Fund                 Plain gifts   Matched gifts    Fitted rates   Extra / 100   Signal")
for name, e in model.items():
    (a,n), (b,m) = e.counts
    print(f"{name:20} {a:4}/{n}     {b:4}/{m}     {e.plain:5.1%} → {e.offered:5.1%}"
          f"       {100*e.incremental_share:6.1f}     {signal(e):5.2f}")
print("Highest conversion", select(model, "offered"))
print("Priority for extra matches", priorities(model))""")
    md("""## 2 · Why a fixed deadline was insufficient

This first experiment holds a single model fixed and replays 500 independent months per condition.
No matching and first come establish the baseline. We also try ranking by conversion with an
offer and by incremental share. The shifted case rotates the six response gains across funds.
Within a month, each policy sees the same fund and random gift draw on every visit.

After observing unused funds, we test a fixed release on fresh monthly seeds. From visit 801 on,
the policy opens any leftover matches to all funds. This first check excludes training uncertainty.""")
    code(source[start:final])
    code("""exploratory = evaluate(model, seed=TEST_SEED, include_release=False)
report = evaluate(model)
for condition in report:
    early = exploratory[condition]["incremental_share"]
    late = report[condition]["late_release"]
    print(condition, "exploratory sponsor RM", early["mean_sponsor_rm"],
          "| new sample, fixed-release sponsor RM", late["mean_sponsor_rm"],
          "| fixed gross Δ and interval", late["gross_delta_vs_first_come_rm_and_95pct_mc_interval"])""")
    md("""## 3 · Protect the first match and screen weak evidence

**Pacing.** Let k be remaining slots and p the mean fitted plain gift probability across funds.
Open to everyone once remaining visits, including the current visit, are at most
**ceil((k + 2√k + 2) / p)**. This buffer is a planning heuristic. It is not a service guarantee.
The pool never re-closes. Only an eligible completed gift spends a match.

**Coverage.** Before release, protect one slot per unserved fund. Permit repeat matches only
if the remaining slots exceed the number of unserved funds.

**Evidence.** Divide the posterior mean difference by its posterior standard deviation.
Each arm contributes variance p(1 − p)/(n + 21). Require a signal above 2.4 in at least two
funds before singling out the best two qualifying scores. This conservative heuristic is
roughly a one-sided 5% normal threshold spread across six comparisons. It does not certify
a causal effect or rank order. With weak evidence all funds can use extra slots. A fund needs
at least 100 observations per arm to enter the ranking.

**Six rules.** Test no sponsor, first come, fixed release, pacing alone, broad access with
first-match protection, and the complete screened policy. Broad access isolates the incremental
contribution of prioritization. Fixed release and pacing alone use unscreened positive scores.""")
    code(source[final:])
    md("""## 4 · Discovery, then a separate test

The discovery run refits on every trial. Pacing alone concentrated funding in a few funds.
The final run introduces fresh pilot and evaluation seeds. It compares 200 and 2,000 visits
per arm per fund and RM100, RM200 and RM400 pools. Each cell has 300 independent pilot/month
pairs. Visits, scenarios and budgets share draws across comparison cells. Never pool them
as independent evidence.

The six conditions are stable, uneven traffic, shifted effects, no effect, low response and
adverse response. In the last condition a match reduces giving by one percentage point from
the plain rate in Foster supplies and Vaccinations. In the low-response case the pilot **and**
evaluation use 1.8% without a match and 2.1% with a 1:1 match for every fund. These are rounded
response rates from [Karlan & List, 2007, Table 2A, panel A](https://doi.org/10.1257/aer.97.5.1774).
Their setting was US direct mail to prior donors. We use its scale to challenge the simulator.
It cannot validate this shelter's rates. Only these two published aggregates are used.""")
    code("""discovery = stress_test(exploratory=True)
print("Discovery, mean funds reached by pacing",
      discovery["results"]["2000"]["scenarios"]["stable"]["200"]["paced"]["funds_reached"])
validation = stress_test()
print("Final study, first month seed", validation["month_seed"], "| Uneven traffic (%)", TRAFFIC)
for size, data in validation["results"].items():
    selected = data["times_selected"]
    print(size, "visits per arm | pilot seed", data["pilot_seed"], "| priority in",
          sum(selected.values())//2, "of", REFITS, "standard pilots", selected)
    for case, pools in data["scenarios"].items():
        for cap, rules in pools.items():
            assert all(row["max_sponsor"] <= int(cap) for row in rules.values())
            assert all(abs(row["gross"] - row["donor"] - row["sponsor"]) <= .011 for row in rules.values())
            assert rules["first_come"]["vs_first"][0] == 0
            if case == "no_effect":
                assert all(row["donor_vs_first"] == [0,0,0] for row in rules.values())
print("All budget and negative-control checks passed.")""")
    md("""## 5 · Does targeting add money?

Each point is the mean within-month difference in gross receipts against first come. Lines are
pointwise 95% Monte Carlo intervals, computed as the paired mean ± 1.96 sample standard errors.
A negative value favors first come. These intervals describe simulation noise under fixed data
generating assumptions. They are neither field confidence intervals nor prediction intervals
for a future month. Monetary differences use unrounded totals.""")
    code('''main_cases = validation["results"]["2000"]["scenarios"]
default = main_cases["stable"]["200"]
labels = {"stable":"Stable response", "skewed":"Uneven traffic", "shifted":"Shifted response",
          "no_effect":"No effect", "low":"Low response", "adverse":"Adverse response"}
try:
    from IPython.display import SVG, display
except ImportError:
    display = None

def plot_differences(cases, budget="200"):
    rows = [(label, cases[key][budget]["shared"]) for key,label in labels.items()]
    limit = max(10, max(abs(x) for _, row in rows for x in row["vs_first"]))
    scale = 210 / limit
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="300" viewBox="0 0 840 300">',
           '<rect width="840" height="300" fill="#fffcf5" rx="14"/>',
           '<g fill="#163f38" font-family="sans-serif" font-size="14">',
           '<text x="20" y="27" font-weight="bold">Gross difference vs first come · RM per 1,000 visits</text>',
           '<path d="M398 42 V266" stroke="#90a99e" stroke-dasharray="4 3"/>',
           '<text x="395" y="286">0</text><text x="625" y="27">Mean and 95% MC interval</text>']
    for i,(label,row) in enumerate(rows):
        value,lo,hi = row["vs_first"]
        y = 61 + i*37
        color = "#106954" if lo > 0 else "#b44424" if hi < 0 else "#61706a"
        svg += [f'<text x="20" y="{y+5}">{label}</text>',
                f'<path d="M{398+lo*scale} {y} H{398+hi*scale}" stroke="{color}" stroke-width="4"/>',
                f'<circle cx="{398+value*scale}" cy="{y}" r="6" fill="{color}"/>',
                f'<text x="625" y="{y+5}">{value:+.2f}  [{lo:+.2f}, {hi:+.2f}]</text>']
        print(f"{label:18} {value:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]   Loss {row['loss_rate']:.1%}")
    if display:
        display(SVG("".join(svg) + "</g></svg>"))

plot_differences(main_cases)
print("Stable difference vs broad access, RM", default["shared"]["vs_broad"])
print("Stable difference in donor money vs first come, RM", default["shared"]["donor_vs_first"])''')
    md("""## 6 · Who misses out?

The stable case trades some gross receipts for wider access. Reaching six funds does not imply
equal allocation or equal need. The adverse case is a deployment warning. A previously effective
offer could become counterproductive even when its historical signal is strong.""")
    code('''print("Rule               Donors  Sponsor    Gross    Mean funds    All six")
for rule,row in default.items():
    print(f"{rule:16} {row['donor']:8.2f} {row['sponsor']:8.2f} {row['gross']:8.2f}"
          f"      {row['funds_reached']:5.2f}        {row['all_six']}/{REFITS}")
print("\\nAverage RM10 matches by fund")
for fund in RATES:
    print(f"{fund:20}", "   ".join(f"{p} {default[p]['by_fund'][fund]:.2f}"
                                  for p in ("first_come", "paced", "broad", "shared")))
print("\\nGross difference vs first come across the entire grid")
for size, data in validation["results"].items():
    print(size, "visits per arm", "   ".join(f"RM{cap}" for cap in POOLS))
    for key,label in labels.items():
        pools = data["scenarios"][key]
        print(f"{label:20}", "  ".join(f"{pools[str(c)]['shared']['vs_first'][0]:+7.2f}" for c in POOLS))''')
    md("""## 7 · What remains after costs?

For 1,000 users, assume one visit per user and a fixed RM10 gift. Use the
[Stripe Malaysia domestic online card schedule](https://stripe.com/en-my/payments/pricing)
of 3% plus RM1 per successful gift as a benchmark. The static demo fits the
[GitHub Pages free public-repository tier](https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site).
Hosting and browser inference are RM0 under that assumption. Stripe is a cost reference only.
Assume one fee-free sponsor settlement. Use a separate RM50 monthly operating allowance as
a sensitivity check. Taxes, chargebacks, compliance, labor and a real payments backend would
need separate quotes. Actual donations are zero.""")
    code('''for rule in ("none","first_come","shared"):
    row = default[rule]
    print(rule, economics(row), "| after RM50 hosting allowance", economics(row, hosting=50)["net"])
print("Extra net vs first come at default costs, RM",
      round(economics(default["shared"])["net"] - economics(default["first_come"])["net"], 2))''')
    md("""## 8 · Decision for a shelter

With stable response, protecting access reached all six funds in 300 months out of 300.
Prioritization added RM33.40 on average relative to protected broad access. With only 200 visits
per arm, the policy assigned priority in 14 of 300 pilots and beat first come by just RM1.07.
A new shelter should start with broad access. Collecting 24,000 visits at 1,000 visits a month
would take two years. No historic pilot is assumed available to a real shelter.

A visitor might switch funds, return or wait for a match. The paired simulator uses a shared
random draw, so it assumes individual behavior changes only in the direction of each fund's effect.
Its loss frequencies depend on that coupling. It cannot establish real uplift, sponsor demand or
the likely mix of larger gifts. No identifiable donor information is needed.

For a field test, randomize comparable shelter cycles to first come, broad access and screened
priority with equal budgets. Keep a contemporaneous control. Predefine net receipts per eligible
visit as the primary endpoint and track reach, unused funds, refunds and suspected abuse.
Suspend prioritization if net performance deteriorates. If offers themselves deter donors,
pause the matching campaign and investigate before continuing.""")
    return dict(cells=cells, nbformat=4, nbformat_minor=5, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})


def render_demo(model, validation):
    payload = dict(rates={k:[v.plain, v.offered] for k,v in model.items()},
                   counts={k:v.counts for k,v in model.items()}, screen=m.SCREEN,
                   early=m.priorities(model), release_after=m.RELEASE_AFTER,
                   gift=m.GIFT, budget=m.CAP, horizon=m.HORIZON,
                   schedule=m.release_schedule(model), study=validation)
    template = (HERE / "demo.template.html").read_text()
    assert template.count("__MODEL__") == template.count("__ART__") == 1
    art = b64encode((HERE / "assets" / "shelter-pals.webp").read_bytes()).decode("ascii")
    html = template.replace("__ART__", art).replace("__MODEL__", json.dumps(payload, separators=(",",":")))
    (OUT / "demo.html").write_text(html)


def build():
    OUT.mkdir(exist_ok=True)
    model = m.fit(m.pilot(m.RATES, m.TRAIN_SEED))
    report = m.evaluate(model)
    discovery = m.stress_test(exploratory=True)
    validation = m.stress_test()
    write_json("results.json", dict(synthetic_only=True, train_seed=m.TRAIN_SEED,
        check_seed=m.CHECK_SEED, exploratory_seed=m.TEST_SEED, months=500,
        visits_per_month=1000, sponsor_cap_rm=m.CAP, gift_rm=m.GIFT, screen=m.SCREEN,
        release_after=m.RELEASE_AFTER, rates=m.RATES, selected=m.priorities(model),
        estimates={k: asdict(v) for k,v in model.items()},
        exploratory=m.evaluate(model, seed=m.TEST_SEED, include_release=False),
        confirmation=report, discovery=discovery, validation=validation))
    render_demo(model, validation)
    write_json("analysis.ipynb", notebook())
    m.print_stress(validation)
    print("\nEARLIER SINGLE-PILOT CHECK")
    m.print_report(model, report)


if __name__ == "__main__":
    build()
