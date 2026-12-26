"""Shelter Match. Offline simulation in Malaysian ringgit (RM), Python standard library."""
from collections import defaultdict
from dataclasses import dataclass
from math import ceil, sqrt
from random import Random
from statistics import mean, stdev

GIFT = 10
CAP = 200
TRAIN_SEED = 20261217
TEST_SEED = 800_000
CHECK_SEED = 900_000
RELEASE_AFTER = 800
# Invented probabilities P(gift without an offer), P(gift with a match).
# These are scenarios to test a policy, never observations of real donors.
RATES = {
    "Food pantry": (0.080, 0.090),
    "Vaccinations": (0.040, 0.078),
    "Emergency surgery": (0.110, 0.120),
    "Foster supplies": (0.030, 0.060),
    "Rescue transport": (0.045, 0.057),
    "Senior pet care": (0.055, 0.075),
}


def pilot(rates, seed, per_arm=2000):
    """Balanced randomized pilot. Only the assigned arm's outcome is observed."""
    rng = Random(seed)
    for fund, (p0, p1) in rates.items():
        offers = [False, True] * per_arm
        rng.shuffle(offers)
        for offered in offers:
            yield fund, offered, rng.random() < (p1 if offered else p0)


@dataclass(frozen=True)
class Estimate:
    plain: float
    offered: float
    counts: tuple

    @property
    def incremental_share(self):
        # Expected extra donor gifts divided by expected sponsor-funded matches.
        return (self.offered - self.plain) / self.offered


def fit(rows, min_arm=100):
    """Estimate both conversion rates using Beta(1,19) posterior means."""
    groups = defaultdict(lambda: [[0, 0], [0, 0]])
    for fund, offered, gift in rows:
        arm = groups[fund][int(offered)]
        arm[0] += int(gift)
        arm[1] += 1
    return fit_counts(groups, min_arm)


def fit_counts(groups, min_arm=100):
    """Fit from sufficient statistics. Every pair is (successful gifts, visits)."""
    model = {}
    for fund, arms in groups.items():
        if len(arms) != 2 or any(type(n) is not int or type(k) is not int or not 0 <= k <= n
                                for k, n in arms):
            raise ValueError("Invalid arm counts")
        if min(n for _, n in arms) >= min_arm:
            p0, p1 = [(k + 1) / (n + 20) for k, n in arms]
            model[fund] = Estimate(p0, p1, tuple(map(tuple, arms)))
    return model


def signal(e):
    """Posterior mean difference divided by its posterior standard deviation."""
    variance = sum(p * (1 - p) / (n + 21)
                   for p, (_, n) in zip((e.plain, e.offered), e.counts))
    return (e.offered - e.plain) / sqrt(variance)


SCREEN = 2.4


def priorities(model):
    """Use broad access if fewer than two funds clear the evidence threshold."""
    candidates = select({f: e for f, e in model.items() if signal(e) > SCREEN})
    return candidates if len(candidates) == 2 else ()


def select(model, metric="incremental_share", limit=2):
    if metric not in {"incremental_share", "offered"} or limit < 0:
        raise ValueError("Invalid selection policy")
    ranked = sorted(model, key=lambda f: (-getattr(model[f], metric), f))
    return tuple(f for f in ranked if getattr(model[f], metric) > 0)[:limit]


def visits(rates, seed, n=1000):
    """New visitors with a shared random draw across policies for paired comparisons."""
    rng = Random(seed)
    funds = tuple(rates)
    for _ in range(n):
        fund = rng.choice(funds)
        p0, p1 = rates[fund]
        draw = rng.random()
        yield fund, draw < p0, draw < p1


def replay(stream, eligible, budget=CAP, release_after=None):
    """Only completed RM10 donations use a match. No debt or partial promises."""
    if type(budget) is not int or budget < 0:
        raise ValueError("Expected a non-negative integer budget in RM")
    donor = sponsor = 0
    for i, (fund, would_give_plain, would_give_matched) in enumerate(stream):
        released = release_after is not None and i >= release_after
        offer = (fund in eligible or released) and sponsor + GIFT <= budget
        gave = would_give_matched if offer else would_give_plain
        if gave:
            donor += GIFT
            if offer:
                sponsor += GIFT
    return donor, sponsor


def scenarios():
    # Keep baseline rates fixed. Rotate match effects to different campaigns for drift.
    funds = list(RATES)
    effects = [p1 - p0 for p0, p1 in RATES.values()]
    shifted = {f: (p0, p0 + effects[(i + 1) % len(funds)])
               for i, (f, (p0, _)) in enumerate(RATES.items())}
    return {"stable": RATES, "no_effect": {f: (p, p) for f, (p, _) in RATES.items()},
            "shifted": shifted}


def summarize(values):
    avg = mean(values)
    half = 1.96 * stdev(values) / sqrt(len(values))
    return [round(x, 2) for x in (avg, avg - half, avg + half)]


def evaluate(model, months=500, seed=CHECK_SEED, budget=CAP, include_release=True):
    """Freeze the model, then evaluate on fresh matched sets of simulated visits."""
    if months < 2:
        raise ValueError("At least two months are required for an interval")
    policies = {"none": (), "first_come": tuple(RATES),
                "highest_conversion": select(model, "offered"),
                "incremental_share": select(model)}
    if include_release:
        policies["late_release"] = select(model)
    report = {}
    for scenario, rates in scenarios().items():
        outcomes = {policy: [] for policy in policies}
        for i in range(months):
            stream = list(visits(rates, seed + i))
            for policy, allowed in policies.items():
                release = RELEASE_AFTER if policy == "late_release" else None
                outcomes[policy].append(replay(stream, allowed, budget, release))
        report[scenario] = {}
        for policy, pairs in outcomes.items():
            donor, sponsor = zip(*pairs)
            diff = [d - base[0] for d, base in zip(donor, outcomes["first_come"])]
            total = [d + s for d, s in pairs]
            report[scenario][policy] = {
                "mean_donor_rm": round(mean(donor), 2),
                "mean_sponsor_rm": round(mean(sponsor), 2),
                "mean_gross_rm": round(mean(total), 2),
                "max_sponsor_rm": max(sponsor),
                "donor_delta_vs_first_come_rm_and_95pct_mc_interval": summarize(diff),
                "gross_delta_vs_first_come_rm_and_95pct_mc_interval": summarize(
                    [g - sum(base) for g, base in zip(total, outcomes["first_come"])]),
            }
    return report


def print_report(model, report):
    print("SYNTHETIC ONLY   •   RM per 1,000 visits   •   gross before fees")
    print("Eligible funds:", ", ".join(select(model)) or "none")
    print(f"{'Scenario':12} {'Policy':22} {'Donors':>8} {'Sponsor':>8} {'Gross':>8}   Donor Δ vs first come [95% MC]")
    for scenario, policies in report.items():
        for policy, row in policies.items():
            delta, lo, hi = row["donor_delta_vs_first_come_rm_and_95pct_mc_interval"]
            print(f"{scenario:12} {policy:22} {row['mean_donor_rm']:8.2f} "
                  f"{row['mean_sponsor_rm']:8.2f} {row['mean_gross_rm']:8.2f}   "
                  f"{delta:+.2f} [{lo:+.2f}, {hi:+.2f}]")


# Separate from the original single-pilot exploration and confirmation.
HORIZON = 1000
REFITS = 300
PILOT_SEED = 1_100_000
MONTH_SEED = 1_200_000
PILOT_SIZES = (200, 2000)
POOLS = (100, 200, 400)
TRAFFIC = {"Food pantry": 25, "Vaccinations": 5, "Emergency surgery": 50,
           "Foster supplies": 5, "Rescue transport": 5, "Senior pet care": 10}
POLICIES = ("none", "first_come", "late_release", "paced", "broad", "shared")
FINAL_PILOT_SEED = 2_100_000
FINAL_MONTH_SEED = 2_200_000


def release_schedule(model, budget=CAP, horizon=HORIZON):
    """First open visit for each remaining match count. Never use future outcomes.

    Leave a buffer of two square roots plus two gifts over the remaining count.
    This is a conservative planning heuristic, not a probability guarantee.
    """
    if type(budget) is not int or budget < 0 or type(horizon) is not int or horizon < 1:
        raise ValueError("Invalid budget or horizon")
    rate = mean(e.plain for e in model.values()) if model else 0
    schedule = [horizon + 1]  # No matches left.
    for count in range(1, budget // GIFT + 1):
        window = (count + 2 * sqrt(count) + 2) / rate if rate else horizon
        schedule.append(max(1, horizon + 1 - ceil(window)))
    return schedule


def campaign(stream, selected, budget, policy, schedule=()):
    """Replay one policy. Once general access opens it cannot close again."""
    if policy not in POLICIES or type(budget) is not int or budget < 0:
        raise ValueError("Invalid policy or budget")
    remaining = 0 if policy == "none" else budget // GIFT
    if policy in {"paced", "broad", "shared"} and len(schedule) <= remaining:
        raise ValueError("Missing release schedule")
    opened = policy == "first_come"
    matches = dict.fromkeys(RATES, 0)
    unserved = len(matches)
    donor = 0
    for visit, (fund, plain, offered) in enumerate(stream, 1):
        if remaining and not opened:
            if policy in {"paced", "broad", "shared"}:
                opened = visit >= schedule[remaining]
            elif policy == "late_release":
                opened = visit > RELEASE_AFTER
        # Before general release, protect one match per unserved fund.
        priority = fund in selected
        if policy in {"shared", "broad"} and remaining and not opened:
            can_use_extra = policy == "broad" or not selected or priority
            priority = matches[fund] == 0 or (can_use_extra and remaining > unserved)
        eligible = remaining > 0 and (opened or priority)
        gave = offered if eligible else plain
        if gave:
            donor += GIFT
            if eligible:
                remaining -= 1
                unserved -= int(matches[fund] == 0)
                matches[fund] += 1
    return donor, GIFT * sum(matches.values()), matches


def stress_stream(rates, seed, skewed=False):
    """Draw visits independently of the pilot. Only the simulator sees both outcomes."""
    rng = Random(seed)
    funds = tuple(rates)
    weights = [TRAFFIC[f] for f in funds] if skewed else None
    for fund in rng.choices(funds, weights=weights, k=HORIZON):
        draw = rng.random()
        p0, p1 = rates[fund]
        yield fund, draw < p0, draw < p1


def aggregate(runs, baseline, fixed, broad):
    """One independent refit/month pair is the unit of analysis."""
    donor, sponsor, matches = zip(*runs)
    gross = [d + s for d, s, _ in runs]
    delta = [g - d - s for g, (d, s, _) in zip(gross, baseline)]
    return dict(
        donor=round(mean(donor), 2), sponsor=round(mean(sponsor), 2),
        gross=round(mean(gross), 2), max_sponsor=max(sponsor),
        vs_first=summarize(delta),
        donor_vs_first=summarize([d - b[0] for d, b in zip(donor, baseline)]),
        vs_fixed=summarize([g - d - s for g, (d, s, _) in zip(gross, fixed)]),
        vs_broad=summarize([g - d - s for g, (d, s, _) in zip(gross, broad)]) if broad else None,
        all_six=sum(all(row.values()) for row in matches),
        donor_sum=sum(donor), sponsor_sum=sum(sponsor), months=len(runs),
        loss_rate=round(sum(x < 0 for x in delta) / len(runs), 4),
        funds_reached=round(mean(sum(n > 0 for n in row.values()) for row in matches), 2),
        by_fund={f: round(mean(row[f] for row in matches), 3) for f in RATES})


def stress_test(repeats=REFITS, sizes=PILOT_SIZES, budgets=POOLS, *, exploratory=False):
    """Paired comparisons under new fits, traffic mixes and response changes."""
    if not 2 <= repeats <= 10_000:
        raise ValueError("Use 2 to 10,000 independent repetitions")
    policies = POLICIES[:4] if exploratory else POLICIES
    start = PILOT_SEED if exploratory else FINAL_PILOT_SEED
    month_seed = MONTH_SEED if exploratory else FINAL_MONTH_SEED
    cases = {**scenarios(), "skewed": RATES}
    if not exploratory:
        # Rounded response rates from Karlan & List (2007), Table 2A, panel A.
        # This is a scale check, not an estimate of Malaysian online giving.
        cases["low"] = {f: (.018, .021) for f in RATES}
        cases["adverse"] = {f: (p, p - .01 if f in ("Foster supplies", "Vaccinations") else q)
                            for f, (p, q) in RATES.items()}
    results = {}
    for size_idx, size in enumerate(sizes):
        runs = {(scenario, cap): {p: [] for p in policies}
                for scenario in cases for cap in budgets}
        selections = {case: dict.fromkeys(RATES, 0) for case in cases}
        first_seed = start + 10_000 * size_idx
        for i in range(repeats):
            fitted = fit(pilot(RATES, first_seed + i, size))
            for scenario, rates in cases.items():
                # All except the low-response check share a training distribution.
                train = fit(pilot(rates, first_seed + i, size)) if scenario == "low" else fitted
                ranked, screened = select(train), priorities(train)
                for f in (ranked if exploratory else screened):
                    selections[scenario][f] += 1
                schedule = release_schedule(train, max(budgets))
                stream = list(stress_stream(rates, month_seed + i, scenario == "skewed"))
                no_match = campaign(stream, (), 0, "none")
                for cap in budgets:
                    group = runs[scenario, cap]
                    group["none"].append(no_match)
                    for policy in policies[1:]:
                        active = screened if policy == "shared" else ranked
                        group[policy].append(campaign(stream, active, cap, policy, schedule))
        summary = {case: {} for case in cases}
        for (case, cap), group in runs.items():
            summary[case][str(cap)] = {
                name: aggregate(rows, group["first_come"], group["late_release"], group.get("broad"))
                for name, rows in group.items()}
        results[str(size)] = dict(pilot_seed=first_seed, times_selected=selections["stable"],
                                  selections=selections, scenarios=summary)
    return dict(repeats=repeats, visits=HORIZON, month_seed=month_seed,
                skewed_traffic_pct=TRAFFIC, conditions=cases, results=results)


def economics(row, hosting=0, percentage=3, flat=1):
    """Mean receipts from unrounded simulated totals, assuming one visit per user."""
    if min(hosting, percentage, flat) < 0 or percentage > 100:
        raise ValueError("Invalid cost assumptions")
    gifts = row["donor_sum"] / row["months"]
    gross = gifts + row["sponsor_sum"] / row["months"]
    fees = gifts * (percentage / 100 + flat / GIFT)
    return dict(gross=round(gross, 2), fees=round(fees, 2), net=round(gross-fees-hosting, 2))


def print_stress(study, budget=CAP):
    print(f"\nINDEPENDENT REFITS   •   {study['repeats']} paired months   •   RM{budget} pool")
    print("Arm    Scenario    Policy         Gross RM   Δ vs first [95% MC]       Funds reached")
    for size, data in study["results"].items():
        for case, pools in data["scenarios"].items():
            for policy, row in pools[str(budget)].items():
                delta, lo, hi = row["vs_first"]
                print(f"{size:6} {case:11} {policy:13} {row['gross']:9.2f}   "
                      f"{delta:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]   {row['funds_reached']:.2f}/6")
