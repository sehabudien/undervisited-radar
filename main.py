#!/usr/bin/env python3
"""Undervisited Radar: rank small Roblox games likeliest to break 100k visits.

Reads one snapshot JSON from /input/<id>.in and writes {"ranked": [...]}
to /output/<id>.out. The week kind (none / quiet / normal / viral) is read
from the platform drift: the median log-visits slope of established games
(>= 25,000 visits). Eligible games (< 25,000 visits) are scored by an
ensemble of two linear models fitted on the 12 public practice snapshots:
a ridge regression on log final visits (turned into a breakout probability
through its residual spread) and a logistic regression on the breakout
indicator, blended by rank. The shortlist length follows the week kind,
extended only while the next pick still looks more likely than not.
"""
import json
import math
import os
import statistics
import sys

# Fitted on the 12 practice snapshots (2,325 eligible games, 68 breakouts).
MU = [8.060291, 4.568441, 4.727516, 0.014945, 0.179148, 0.201506, 0.656508,
      1.610647, 5.462796, -0.076837, 0.052467, 13.89871, 3.572775, 0.095484,
      0.373333, 3.477665, 10.680952, 0.180191, 0.24053, 2.421592, 6.543975,
      7.052963, 11.931613, -0.001043, 0.104088, 0.814655, 4.928067, 0.003644,
      2.532077, 1.017361, 0.00508, 1.316215, 0.396416, 4.968955]
SD = [1.31499, 1.663157, 1.571009, 0.085962, 0.414739, 0.545763, 1.881368,
      2.095783, 4.712191, 0.143722, 0.029847, 7.748136, 1.581743, 0.293882,
      0.48369, 1.695271, 3.681239, 0.414548, 0.169328, 6.556621, 1.539383,
      1.471542, 4.02776, 0.01847, 0.6871, 0.203296, 1.608376, 0.004324,
      2.811812, 2.560624, 0.018622, 4.772148, 0.349632, 1.41451]
W_RIDGE = [0.86223, -0.013143, 0.304946, 0.291405, 0.117271, -0.343068,
           0.244385, -0.076734, -0.077463, 0.204276, -0.046084, 0.077601,
           0.096604, 0.071093, -0.098644, 0.107574, -0.101086, 0.113097,
           -0.004493, 0.01789, -0.116766, 0.320668, -0.142965, 0.094898,
           0.189552, 0.046165, -0.13415, -0.003484, -0.053389, -0.331492,
           0.051773, 0.119389, 0.50869, 0.237212]
B_RIDGE = 9.049839
SIGMA = 0.5127
W_LOGIT = [0.397625, -0.352668, 0.272579, 1.395721, 0.227848, -0.753314,
           -0.094784, -0.778423, -0.429262, 1.073384, 0.618507, 0.827904,
           0.355548, -1.245407, -1.939944, 0.50159, -1.613865, 0.15318,
           0.431115, 0.580527, 0.546006, 0.734958, -0.040114, 1.678252,
           0.63557, 0.794427, 0.19613, -1.072111, -0.890023, -0.629127,
           0.191409, 0.64673, 0.392983, 1.058084]
B_LOGIT = -8.092231
# Ridge on log growth multiple; blended in only in viral weeks, where the
# top 10 must be the fastest growers among many breakouts.
W_GROWTH = [-0.087432, 0.002166, 0.306931, 0.292075, 0.11738, -0.345409,
            0.23997, -0.065526, -0.074921, 0.201001, 0.162182, 0.107708,
            0.063454, 0.06876, -0.094946, 0.109827, -0.115577, 0.113278,
            0.009099, 0.013056, -0.162579, 0.2742, -0.11395, 0.093272,
            0.19932, 0.046661, -0.125153, -0.107265, -0.076208, -0.335696,
            0.05177, 0.120192, 0.556346, -0.091866]
B_GROWTH = 0.989548


def med(xs):
    return statistics.median(xs) if xs else 0.0


def slope(ys):
    """Least-squares slope of ys against 0..len(ys)-1."""
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if not den:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def platform_drift(games):
    """Median log-visits slope of established games: the week's weather."""
    established = [g for g in games if g["visits"] >= 25000] or games
    return statistics.median(
        slope([math.log(v + 1) for v in g["daily_visits"]]) for g in established)


def week_kind(drift):
    if drift < -0.016:
        return "none"
    if drift < -0.0015:
        return "quiet"
    if drift < 0.012:
        return "normal"
    return "viral"


def features(g, drift):
    d = [float(v) for v in g["daily_visits"]]
    n = len(d)
    visits = float(g["visits"])
    fav = float(g.get("favorites", 0))
    sess = float(g.get("avg_session_min", 0))
    age = float(g.get("days_since_release", n))
    recent = med(d[-3:])
    prev = med(d[-7:-3]) if n >= 7 else med(d[:-3] or d)
    first_nz = next((i for i, v in enumerate(d) if v > 0), n - 1)
    live = d[first_nz:]
    s_all = slope([math.log(v + 1) for v in live]) if len(live) >= 3 else 0.0
    s7 = slope([math.log(v + 1) for v in d[-7:]])
    s5 = slope([math.log(v + 1) for v in d[-5:]])
    mx = max(d) if d else 0.0
    argmax = d.index(mx) if d else 0
    spike = math.log((mx + 1) / (med(d) + 1))
    post = d[argmax:]
    post_slope = slope([math.log(v + 1) for v in post]) if len(post) >= 3 else 0.0
    fav_share = fav / max(visits, 1.0)
    need = math.log(max((100000.0 - visits) / 30.0, 0.0) + 1) - math.log(recent + 1)
    rate = max(min(s7, 0.35), -0.2)
    if abs(rate) < 1e-6:
        proj30 = recent * 30.0
    else:
        proj30 = recent * (math.exp(rate * 30) - 1) / (math.exp(rate) - 1) * math.exp(rate)
    young = 1.0 if age <= 3 else 0.0
    return [
        math.log(visits + 1),
        math.log(recent + 1),
        math.log(d[-1] + 1) if d else 0.0,
        s_all, s7, s5,
        math.log((recent + 1) / (prev + 1)),
        spike, float(n - 1 - argmax), post_slope,
        fav_share, sess,
        math.log(age), young, 1.0 if age > 60 else 0.0,
        need,
        math.log(visits + proj30 + 1),
        s7 - drift,
        fav_share * math.log(recent + 1),
        sess * s7,
        math.log(sum(d[-7:]) + 1),
        math.log(sum(d) + 1),
        float(len(live)),
        drift,
        s5 - slope([math.log(v + 1) for v in d[-10:-5]]) if n >= 10 else 0.0,
        (min(d[-3:]) + 1) / (recent + 1),
        math.log(max(d[-3:]) + 1) if d else 0.0,
        fav_share * fav_share,
        sess * sess / 100.0,
        s7 * math.log(recent + 1),
        young * fav_share,
        young * sess,
        sum(d[-7:]) / max(visits, 1.0),
        math.log(fav + 1),
    ]


def breakout_probs(games, drift):
    """(ridge probability, logistic probability, growth score) per game."""
    out = []
    for g in games:
        x = features(g, drift)
        z = [(x[i] - MU[i]) / SD[i] for i in range(len(x))]
        log_final = B_RIDGE + sum(z[i] * W_RIDGE[i] for i in range(len(z)))
        p_ridge = 1 - 0.5 * (1 + math.erf(
            (math.log(100000) - log_final) / (SIGMA * math.sqrt(2))))
        logit = B_LOGIT + sum(z[i] * W_LOGIT[i] for i in range(len(z)))
        p_logit = 1 / (1 + math.exp(-logit))
        growth = B_GROWTH + sum(z[i] * W_GROWTH[i] for i in range(len(z)))
        out.append((p_ridge, p_logit, growth))
    return out


def rank_norm(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    for rank, i in enumerate(order):
        ranks[i] = rank / max(len(values) - 1, 1)
    return ranks


def solve(snapshot):
    games = snapshot["games"]
    if not games:
        return []
    drift = platform_drift(games)
    kind = week_kind(drift)
    if kind == "none":
        return []
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    probs = breakout_probs(eligible, drift)
    blend = [a + 2 * b for a, b in zip(rank_norm([p[0] for p in probs]),
                                       rank_norm([p[1] for p in probs]))]
    if kind == "viral":
        blend = [s + 0.5 * r for s, r in zip(blend,
                                             rank_norm([p[2] for p in probs]))]
    ranked = sorted(range(len(eligible)),
                    key=lambda i: (-blend[i], eligible[i]["id"]))
    mean_p = [0.5 * (probs[i][0] + probs[i][1]) for i in ranked]
    if kind == "viral":
        length = 10
    elif kind == "quiet":
        length, cap = 2, 4
        while length < cap and length < len(ranked) and mean_p[length] > 0.5:
            length += 1
    else:
        length, cap = 6, 8
        while length < cap and length < len(ranked) and mean_p[length] > 0.5:
            length += 1
    return [eligible[i]["id"] for i in ranked[:length]]


def io_paths(argv):
    if len(argv) >= 3:
        return argv[1], argv[2]
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        raise SystemExit("no .in file in " + in_dir)
    stem = names[0][:-3]
    return os.path.join(in_dir, names[0]), os.path.join(out_dir, stem + ".out")


def main(argv):
    in_path, out_path = io_paths(argv)
    with open(in_path, encoding="utf-8-sig") as f:
        snapshot = json.load(f)
    ranked = solve(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main(sys.argv)
