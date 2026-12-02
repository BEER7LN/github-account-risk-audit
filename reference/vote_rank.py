import collections

BOOT = 20000
SEED = 20261123
TEMPERATURES = (0.0, 0.3, 0.5, 0.7, 1.0)
PAPER_NAME = {"W": "W", "A1": "S", "C2": "W_J", "P": "P", "C4": "P_J", "C5": "C_5"}


def aggregate(cast):
    ordered = [cast[t] for t in TEMPERATURES]
    counts = collections.Counter(ordered)
    top = max(counts.values())
    return next((v for v in ordered if counts[v] == top))


def auc_from_hist(pos, neg):
    below = 0
    concordant = 0.0
    for k in range(len(pos)):
        concordant += pos[k] * (below + 0.5 * neg[k])
        below += neg[k]
    return concordant / (sum(pos) * sum(neg))


def pct(values, lo, hi):
    ordered = sorted(values)
    return [
        round(ordered[int(lo * len(ordered))], 6),
        round(ordered[min(int(hi * len(ordered)), len(ordered) - 1)], 6),
    ]


def curve(points):
    pts = sorted({(0.0, 0.0), (1.0, 1.0)} | {(p["fpr"], p["tpr"]) for p in points})
    best = {}
    for x, y in pts:
        best[x] = max(best.get(x, 0.0), y)
    return sorted(best.items())


def interpolate(poly, x):
    for (x0, y0), (x1, y1) in zip(poly, poly[1:]):
        if x0 <= x <= x1:
            return y1 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    raise ValueError(x)


def vote_rank(rows, conds, score, label, rng):
    y = [r["human_label"] != "Benign" for r in rows]
    n = len(rows)
    s = {c: [score[c][r["account_id"]] for r in rows] for c in conds}
    out = {}
    for c in conds:
        pos = [0] * 6
        neg = [0] * 6
        for v, t in zip(s[c], y):
            (pos if t else neg)[v] += 1
        roc = []
        for threshold in (5, 4, 3, 2, 1):
            tp = sum(pos[threshold:])
            fp = sum(neg[threshold:])
            roc.append(
                {
                    "min_non_benign_votes": threshold,
                    "tp": tp,
                    "fp": fp,
                    "tpr": round(tp / sum(pos), 6),
                    "fpr": round(fp / sum(neg), 6),
                }
            )
        tp = sum(
            (1 for r, t in zip(rows, y) if t and label[c][r["account_id"]] != "Benign")
        )
        fp = sum(
            (
                1
                for r, t in zip(rows, y)
                if not t and label[c][r["account_id"]] != "Benign"
            )
        )
        hard_vs_three = sum(
            (
                (label[c][r["account_id"]] != "Benign") != (v >= 3)
                for r, v in zip(rows, s[c])
            )
        )
        out[c] = {
            "paper_name": PAPER_NAME[c],
            "reference_risk_vote_histogram": pos,
            "reference_Benign_vote_histogram": neg,
            "accounts_with_zero_non_benign_votes": pos[0] + neg[0],
            "threshold_roc": roc,
            "auc": round(auc_from_hist(pos, neg), 6),
            "aggregate_operating_point": {
                "tp": tp,
                "fp": fp,
                "tpr": round(tp / sum(pos), 6),
                "fpr": round(fp / sum(neg), 6),
                "youden_j": round(tp / sum(pos) - fp / sum(neg), 6),
            },
            "aggregate_label_vs_three_vote_threshold_disagreements": hard_vs_three,
        }
    auc_draws = {c: [] for c in conds}
    j_draws = {c: [] for c in conds}
    hard = {c: [label[c][r["account_id"]] != "Benign" for r in rows] for c in conds}
    for _ in range(BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        n_pos = sum((y[i] for i in idx))
        if n_pos in (0, n):
            continue
        for c in conds:
            pos = [0] * 6
            neg = [0] * 6
            tp = fp = 0
            sc, hc = (s[c], hard[c])
            for i in idx:
                if y[i]:
                    pos[sc[i]] += 1
                    tp += hc[i]
                else:
                    neg[sc[i]] += 1
                    fp += hc[i]
            auc_draws[c].append(auc_from_hist(pos, neg))
            j_draws[c].append(tp / n_pos - fp / (n - n_pos))
    family = len(conds) - 1
    tail = 0.05 / (2 * family)
    for c in conds:
        d_auc = [a - b for a, b in zip(auc_draws[c], auc_draws["W"])]
        d_j = [a - b for a, b in zip(j_draws[c], j_draws["W"])]
        out[c]["auc_bootstrap95"] = pct(auc_draws[c], 0.025, 0.975)
        out[c]["j_bootstrap95"] = pct(j_draws[c], 0.025, 0.975)
        out[c]["auc_minus_W"] = round(out[c]["auc"] - out["W"]["auc"], 6)
        out[c]["j_minus_W"] = round(
            out[c]["aggregate_operating_point"]["youden_j"]
            - out["W"]["aggregate_operating_point"]["youden_j"],
            6,
        )
        if c != "W":
            out[c]["auc_minus_W_bootstrap95"] = pct(d_auc, 0.025, 0.975)
            out[c]["auc_minus_W_bonferroni_family95"] = pct(d_auc, tail, 1 - tail)
            out[c]["j_minus_W_bootstrap95"] = pct(d_j, 0.025, 0.975)
    w_curve = curve(out["W"]["threshold_roc"])
    for c in conds:
        if c == "W":
            continue
        out[c]["threshold_points_against_W_curve"] = [
            {
                "min_non_benign_votes": p["min_non_benign_votes"],
                "fpr": p["fpr"],
                "tpr": p["tpr"],
                "W_curve_tpr_at_same_fpr": round(interpolate(w_curve, p["fpr"]), 6),
                "tpr_minus_W_curve": round(
                    p["tpr"] - interpolate(w_curve, p["fpr"]), 6
                ),
            }
            for p in out[c]["threshold_roc"]
        ]
    return {
        "n": n,
        "reference_risk": sum(y),
        "reference_Benign": n - sum(y),
        "bootstrap_draws_used": len(auc_draws["W"]),
        "bonferroni_family_size": family,
        "conditions": out,
    }
