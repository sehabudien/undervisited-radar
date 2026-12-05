"""Undervisited Radar: rank small games likeliest to break 100k visits.

Reads each snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the
directories; two path arguments name one input and one output file).

Method, fitted on the kit's 12 public practice snapshots (2,325 eligible
games, 68 breakouts) and checked leave-one-snapshot-out:
  * Week kind from platform drift: the median log-visits slope of the
    established games (>= 25k visits) separates none / quiet / normal /
    viral weeks cleanly in practice. A none week is answered with an
    empty list, the only answer that passes it.
  * Ranking by an ensemble of two linear models over engineered features
    (recent level, sustained log-growth, spike jump and post-spike decay,
    favorites share and session length as staying-power signals, age,
    exponential-continuation projections, drift interactions):
    a ridge regression on log final visits and a logistic regression on
    the breakout indicator, combined by rank.
  * List length chosen to maximise expected test points: calibrated
    breakout probabilities for the top picks are enumerated over every
    hit/miss pattern and the week's breakout-count range, scoring each
    pattern with the contest's discounted-gain formula and its
    0.2 / 0.4 / 0.6 bars. Viral weeks always list 10 (more than 10
    breakouts, so extra picks cannot dilute the denominator).
"""

import itertools
import json
import math
import os
import statistics as st
import sys

# Fitted on the practice snapshots: feature means / scales shared by both
# models, ridge weights (W_A, log final visits) and logistic weights
# (W_B, breakout indicator, positive class weighted 5x).
MU = [
    0.000000, 8.060291, 4.568441, 4.727516, 4.624823, 0.149449, 0.142510, -0.768370, 0.415214, 0.524672,
    1.389871, 1.682898, 0.892280, 3.651685, 0.022366, 0.127312, 0.373333, 0.461505, 1.142664, 2.245332,
    0.420215, 0.677333, 0.294106, -0.009569, 0.045835, 5.243498, 9.428760, 9.483843, 9.455764, 2.405301,
    6.386616, 0.274918, 1.322387, 4.188109, 7.052963, 0.126578, 0.037615, 0.928605,
]
SD = [
    1.000000, 1.314990, 1.663157, 1.571009, 1.502240, 0.859617, 1.419741, 1.437218, 1.240628, 0.298470,
    0.774814, 0.858473, 0.876060, 1.480906, 0.147869, 0.333322, 0.483690, 0.498516, 0.647006, 2.170075,
    0.362476, 0.269529, 0.329076, 0.187812, 0.168681, 1.677768, 1.928343, 2.041499, 1.964624, 1.693284,
    4.482729, 1.594341, 1.025762, 1.780212, 1.471542, 0.852169, 0.286777, 4.965981,
]
W_A = [
    9.049550, 0.529002, -0.339361, 0.293077, 0.356328, 0.013368, -0.189631, 0.013547, -0.033419, -0.012544,
    0.053866, 0.036153, -0.118732, 0.128554, 0.070552, 0.076386, -0.004808, 0.074472, -0.462421, -0.150010,
    -0.047774, 0.095213, -0.129168, 0.073333, 0.093765, 1.046034, 0.519837, 0.280469, -0.194995, 0.074991,
    0.035682, 0.128752, 0.041426, -0.049250, -0.795752, -0.157484, 0.172294, 0.004809,
]
W_B = [
    -5.698077, -0.258413, -0.210470, 1.561584, 0.300233, -1.934946, -0.950550, 0.246613, 0.209993, 0.398630,
    0.962143, 0.862245, -1.405487, 1.106788, -0.547569, 0.310939, -2.198065, 0.050356, -0.975485, -0.687774,
    -0.441524, 0.160737, 0.185063, 1.161520, -0.006366, -0.218816, 1.808787, 0.295648, -0.422723, 0.285274,
    -0.097410, -0.013247, -0.107266, 0.104065, -0.870841, 0.837349, 0.340353, 1.750702,
]


def slope(daily):
    """Least-squares slope of log(daily + 1) against day index."""
    n = len(daily)
    if n < 3:
        return 0.0
    xs = list(range(n))
    ys = [math.log(x + 1) for x in daily]
    mx = st.mean(xs)
    my = st.mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def platform_drift(games):
    """Median growth slope of established games: the week-kind signal."""
    est = [g for g in games
           if g.get('visits', 0) >= 25000 and g.get('daily_visits')
           and min(g['daily_visits']) > 20]
    if len(est) < 5:
        est = [g for g in games if g.get('visits', 0) >= 25000 and g.get('daily_visits')]
    if not est:
        return 0.0
    return st.median([slope(g['daily_visits']) for g in est])


def week_kind(drift):
    if drift < -0.017:
        return 'none'
    if drift < -0.0015:
        return 'quiet'
    if drift < 0.012:
        return 'normal'
    return 'viral'


def features(g, drift):
    d = g.get('daily_visits') or [0]
    n = len(d)
    age = max(1, int(g.get('days_since_release') or 1))
    visits = max(0, int(g.get('visits') or 0))
    fav = (g.get('favorites') or 0) / max(1, visits)
    sess = float(g.get('avg_session_min') or 0.0)
    last3 = st.median(d[-3:])
    last7 = sum(d[-7:]) / min(7, n)
    hist = d[-min(n, age):] if age < n else d
    sl = slope(hist)
    sl7 = slope(d[-7:]) if n >= 7 and age >= 7 else sl
    mx = max(d)
    mxpos = d.index(mx)
    before = d[:mxpos]
    jump = mx / max(1.0, st.median(before)) if before else 1.0
    sl_after = slope(d[mxpos:])
    qual = fav * 10 + sess / 12
    tail = hist[-7:]
    cv = 0.0
    if len(tail) > 1 and st.mean(tail) > 0:
        cv = st.pstdev(tail) / st.mean(tail)
    nonzero = [x for x in d if x > 0]

    def proj(s):
        s = max(-0.05, min(0.22, s))
        return math.log(visits + max(last3, 1) *
                        sum(math.exp(s * t) for t in range(1, 31)))

    return [
        1.0,
        math.log1p(visits),
        math.log1p(last3),
        math.log1p(d[-1]),
        math.log1p(last7),
        sl * 10,
        sl7 * 10,
        sl_after * 10,
        math.log((last3 + 10) / (st.median(d[-7:-3]) + 10)) if n >= 7 else 0.0,
        fav * 10,
        sess / 10,
        qual,
        qual * qual / 4,
        math.log1p(age),
        1.0 if age == 1 else 0.0,
        1.0 if age <= 4 else 0.0,
        1.0 if age > 60 else 0.0,
        1.0 if 8 <= age <= 60 else 0.0,
        math.log1p(mx / max(1.0, st.median(nonzero) if nonzero else 1.0)),
        math.log1p(jump),
        (n - 1 - mxpos) / 13,
        d[-1] / max(1, mx),
        cv,
        drift * 10,
        drift * sl * 100,
        math.log1p(mx),
        proj(sl),
        proj(sl7),
        proj(sl + drift),
        math.log1p(last3) * fav * 10,
        math.log1p(last3) * sess / 10,
        sl * qual * 10,
        qual * (1.0 if last3 < 400 else 0.0),
        math.log1p(min(d[-3:])),
        math.log1p(sum(d)),
        (1.0 if age == 1 else 0.0) * math.log1p(d[-1]),
        (1.0 if age == 1 else 0.0) * qual,
        math.log1p(last3) * sl * 10,
    ]


def model_score(x, weights):
    return sum(w * (v - m) / s for w, v, m, s in zip(weights, x, MU, SD))


def rank_norm(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    for rank, i in enumerate(order):
        ranks[i] = rank / max(1, len(values) - 1)
    return ranks


def choose_length(probs, kind):
    """List length maximising expected points over hit patterns and bars."""
    if kind == 'none':
        return 0
    if kind == 'viral':
        return min(10, len(probs))
    lo, hi = (2, 4) if kind == 'quiet' else (4, 8)
    disc = [1.0 / math.log2(i + 2) for i in range(10)]
    best_k, best_value = 1, -1.0
    for k in range(1, min(10, len(probs)) + 1):
        expected = 0.0
        for bits in itertools.product((0, 1), repeat=k):
            prob = 1.0
            for i, b in enumerate(bits):
                prob *= probs[i] if b else 1.0 - probs[i]
            gained = sum(disc[i] for i, b in enumerate(bits) if b)
            for nbr in range(lo, hi + 1):
                denom = sum(disc[:max(k, min(nbr, 10))])
                s = gained / denom if denom else 0.0
                expected += prob * sum(s >= bar for bar in (0.2, 0.4, 0.6))
        if expected > best_value:
            best_k, best_value = k, expected
    return best_k


def ranked_picks(snapshot):
    games = snapshot.get('games') or []
    drift = platform_drift(games)
    kind = week_kind(drift)
    eligible = [g for g in games if (g.get('visits') or 0) < 25000 and g.get('id')]
    if kind == 'none' or not eligible:
        return []
    # Score every game, not only the eligible ones: rank-normalising over
    # the whole snapshot uses the established games as a reference
    # population, which ranked better in leave-one-snapshot-out checks
    # than normalising over the eligible subset alone.
    feats = [features(g, drift) for g in games]
    score_a = [model_score(x, W_A) for x in feats]
    score_b = [model_score(x, W_B) for x in feats]
    rank_a = rank_norm(score_a)
    rank_b = rank_norm(score_b)
    order = sorted((i for i, g in enumerate(games)
                    if (g.get('visits') or 0) < 25000 and g.get('id')),
                   key=lambda i: (-(rank_a[i] + rank_b[i]), -score_a[i],
                                  str(games[i]['id'])))
    probs = []
    for i in order[:10]:
        # Calibrated on practice: breakout rate by predicted log final.
        probs.append(1.0 / (1.0 + math.exp(-(score_a[i] - 11.35) / 0.28)))
    k = choose_length(probs, kind)
    return [str(games[i]['id']) for i in order[:k]]


def solve_file(in_path, out_path):
    with open(in_path, 'r', encoding='utf-8-sig') as fh:
        snapshot = json.load(fh)
    answer = {'ranked': ranked_picks(snapshot)}
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as fh:
        fh.write(json.dumps(answer) + '\n')


def main(argv):
    if len(argv) >= 3:
        solve_file(argv[1], argv[2])
        return 0
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    if not os.path.isdir(in_dir):
        in_dir = 'input'
    if not os.path.isdir(out_dir) and not os.environ.get('MAKEFUN_OUTPUT_DIR'):
        out_dir = 'output'
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith('.in'):
            solve_file(os.path.join(in_dir, name),
                       os.path.join(out_dir, name[:-3] + '.out'))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
