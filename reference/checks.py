import argparse
import csv
import gzip
import collections
import json
import random
from pathlib import Path

SEED, BOOT = (20261207, 20000)


def rd(p):
    p = PKG / p
    with (gzip.open if p.suffix == ".gz" else open)(
        p, "rt", encoding="utf-8-sig", newline=""
    ) as h:
        return list(csv.DictReader(h))


def flag(label):
    return label in ("Likely Malicious", "Malicious")


def auc_hist(pos, neg):
    below, conc = (0, 0.0)
    for k in range(6):
        conc += pos[k] * (below + 0.5 * neg[k])
        below += neg[k]
    return conc / (sum(pos) * sum(neg))


def hist(scores, y):
    pos, neg = ([0] * 6, [0] * 6)
    for s, t in zip(scores, y):
        (pos if t else neg)[s] += 1
    return (pos, neg)


def compare():
    acc = {r["account_id"]: r for r in rd("01_runs/accounts.csv.gz")}
    ev = [a for a, r in acc.items() if r["fewshot"] == "0"]
    enr = [a for a in ev if acc[a]["P"]]
    ref = rd("04_reference/final_reference.csv")
    sec = {r["account_id"]: r for r in rd("04_reference/second_ratings.csv")}
    final = lambda r: r["human_label"]
    init = (
        lambda r: sec[r["account_id"]]["prior_label"]
        if r["account_id"] in sec
        else r["human_label"]
    )
    core = [r for r in ref if r["core_sample"] == "True"]
    det = [r for r in core if final(r) != "Unknown"]
    ebase = [r for r in det if r["pool"] == "c3"]
    res = {
        "frames": {
            "evaluation": len(ev),
            "enriched": len(enr),
            "random_base": len(core),
            "random_base_determinate": len(det),
            "enriched_random_base_determinate": len(ebase),
        }
    }
    cov = collections.Counter()
    for r in ref:
        stage = "base" if r["core_sample"] == "True" else "targeted"
        grp = (
            "Unknown"
            if final(r) == "Unknown"
            else "W_flagged"
            if flag(acc[r["account_id"]]["W"])
            else "W_Benign"
        )
        cov[stage, grp, r["account_id"] in sec] += 1
    res["second_rating_coverage"] = {
        f"{s}/{g}": {
            "double_rated": cov[s, g, True],
            "total": cov[s, g, True] + cov[s, g, False],
        }
        for s in ("base", "targeted")
        for g in ("W_flagged", "W_Benign", "Unknown")
    }
    res["final_differs_from_initial"] = {
        "all": sum(
            (
                sec[r["account_id"]]["prior_label"] != final(r)
                for r in ref
                if r["account_id"] in sec
            )
        ),
        "enriched_random_base": sum((init(r) != final(r) for r in ebase)),
    }

    def votes(c):
        v = collections.defaultdict(dict)
        for r in rd(f"01_runs/votes/{c}.csv.gz"):
            v[r["account_id"]][float(r["temperature"])] = r["label"]
        return {a: sum((flag(l) for l in d.values())) for a, d in v.items()}

    names = {"W": "W", "A1": "S", "C2": "W_J", "P": "P", "C4": "P_J", "C5": "C_5"}
    score = {c: votes(c) for c in names}
    rng = random.Random(SEED)
    auc_results = {}
    for tag, lab in (("final", final), ("first_annotator_initial", init)):
        rows = [r for r in ebase if lab(r) != "Unknown"]
        y = [lab(r) != "Benign" for r in rows]
        sw = [score["W"][r["account_id"]] for r in rows]
        sp = [score["P"][r["account_id"]] for r in rows]
        draws = []
        n = len(rows)
        for _ in range(BOOT):
            idx = [rng.randrange(n) for _ in range(n)]
            yy = [y[i] for i in idx]
            if all(yy) or not any(yy):
                continue
            draws.append(
                auc_hist(*hist([sp[i] for i in idx], yy))
                - auc_hist(*hist([sw[i] for i in idx], yy))
            )
        draws.sort()
        aw, ap = (auc_hist(*hist(sw, y)), auc_hist(*hist(sp, y)))
        auc_results[tag] = {
            "n": n,
            "reference_risk": sum(y),
            "reference_Benign": n - sum(y),
            "auc_W": round(aw, 4),
            "auc_P": round(ap, 4),
            "diff": round(ap - aw, 4),
            "diff_95": [
                round(draws[int(0.025 * len(draws))], 3),
                round(draws[int(0.975 * len(draws))], 3),
            ],
        }
    res["initial_ratings_auc"] = auc_results["first_annotator_initial"]
    res["enriched_base"] = {
        c: {
            "flagged_reference_risk": sum(
                (flag(acc[r["account_id"]][c]) for r in ebase if final(r) != "Benign")
            ),
            "flagged_reference_Benign": sum(
                (flag(acc[r["account_id"]][c]) for r in ebase if final(r) == "Benign")
            ),
            "exact_agreement": sum(
                (acc[r["account_id"]][c] == final(r) for r in ebase)
            ),
        }
        for c in ("W", "P")
    }
    res["enriched_base"]["constant_Benign_agreement"] = sum(
        (final(r) == "Benign" for r in ebase)
    )
    pos = [r["account_id"] for r in ebase if final(r) != "Benign"]
    neg = [r["account_id"] for r in ebase if final(r) == "Benign"]
    sg = lambda x: (x > 0) - (x < 0)
    cnt, con = (collections.Counter(), collections.Counter())
    for p in pos:
        for q in neg:
            a = sg(score["W"][p] - score["W"][q])
            b = sg(score["P"][p] - score["P"][q])
            k = (
                "unchanged"
                if a == b
                else "enter_tie"
                if b == 0
                else "leave_tie"
                if a == 0
                else "reverse"
            )
            cnt[k] += 1
            con[k] += (b - a) / 2
    tot = len(pos) * len(neg)
    res["pair_decomposition"] = {
        "pairs": tot,
        "counts": dict(cnt),
        "contribution": {k: round(v / tot, 5) for k, v in con.items()},
    }
    h = {}
    for tag, rows, conds in (
        ("base_296", det, ("W", "A1", "C2")),
        ("enriched_base_147", ebase, tuple(names)),
    ):
        y = [final(r) != "Benign" for r in rows]
        for c in conds:
            p, q = hist([score[c][r["account_id"]] for r in rows], y)
            h[f"{tag}/{names[c]}"] = {
                "reference_risk": p,
                "reference_Benign": q,
                "auc": round(auc_hist(p, q), 4),
            }
    res["vote_histograms"] = h
    return res


LABELS = ("Benign", "Likely Malicious", "Malicious")


def selectivity():
    acc = {
        r["account_id"]: r
        for r in csv.DictReader(
            gzip.open(PKG / "01_runs/accounts.csv.gz", "rt", encoding="utf-8-sig")
        )
    }
    ref = {
        r["account_id"]: r
        for r in csv.DictReader(
            open(PKG / "04_reference/final_reference.csv", encoding="utf-8-sig")
        )
    }
    base = [
        a
        for a, r in ref.items()
        if r["core_sample"] == "True"
        and r["human_label"] in LABELS
        and (acc[a]["fewshot"] == "0")
    ]
    enr = [a for a in base if acc[a]["P"] != ""]
    out = {"random_base": len(base), "enriched_random_base": len(enr)}

    def group(S, risk):
        return [
            a
            for a in S
            if (ref[a]["human_label"] != "Benign") == risk and acc[a]["W"] != "Benign"
        ]

    for name, S, net in (
        ("random_base_raw", base, False),
        ("enriched_base", enr, True),
    ):
        res = {}
        for g, risk in (("reference_risk", True), ("reference_Benign", False)):
            F = group(S, risk)
            e = sum((acc[a]["C2"] == "Benign" for a in F))
            d = {
                "W_flagged": len(F),
                "Benign_after_edit": e,
                "edit_release": round(100 * e / len(F), 2),
            }
            if net:
                r = sum((acc[a]["Wr"] == "Benign" for a in F))
                d.update(
                    {
                        "Benign_after_rerun": r,
                        "rerun_release": round(100 * r / len(F), 2),
                        "net_release": round(100 * (e - r) / len(F), 2),
                    }
                )
            res[g] = d
        out[name] = res
    rng = random.Random(20261202)
    diffs = []
    for _ in range(10000):
        s = [rng.choice(enr) for _ in enr]
        v = []
        for risk in (True, False):
            F = group(s, risk)
            if not F:
                break
            v.append(
                sum(
                    ((acc[a]["C2"] == "Benign") - (acc[a]["Wr"] == "Benign") for a in F)
                )
                / len(F)
            )
        if len(v) == 2:
            diffs.append(100 * (v[0] - v[1]))
    diffs.sort()
    eb = out["enriched_base"]
    out["enriched_base"]["net_difference_risk_minus_Benign"] = {
        "point": round(
            eb["reference_risk"]["net_release"] - eb["reference_Benign"]["net_release"],
            2,
        ),
        "CI95": [
            round(diffs[int(0.025 * len(diffs))], 2),
            round(diffs[int(0.975 * len(diffs)) - 1], 2),
        ],
        "valid_draws": len(diffs),
    }
    return out


def agreement():
    L = ("Benign", "Likely Malicious", "Malicious")
    ref = {
        r["account_id"]: r
        for r in csv.DictReader(
            open(PKG / "04_reference/final_reference.csv", encoding="utf-8-sig")
        )
    }
    sr = {
        r["account_id"]: r
        for r in csv.DictReader(
            open(PKG / "04_reference/second_ratings.csv", encoding="utf-8-sig")
        )
    }
    acc = {
        r["account_id"]: r
        for r in csv.DictReader(
            gzip.open(PKG / "01_runs/accounts.csv.gz", "rt", encoding="utf-8-sig")
        )
    }

    def kap(P, binary=False):
        f = (lambda x: x != "Benign") if binary else lambda x: x
        a = [f(x) for x, _ in P]
        b = [f(y) for _, y in P]
        n = len(a)
        po = sum((x == y for x, y in zip(a, b))) / n
        pe = sum((a.count(c) / n * b.count(c) / n for c in set(a) | set(b)))
        return (po - pe) / (1 - pe) if pe < 1 else None

    def ci(P, binary):
        rng = random.Random(20261124)
        ks = []
        for _ in range(2000):
            k = kap([rng.choice(P) for _ in P], binary)
            if k is not None:
                ks.append(k)
        ks.sort()
        return [
            round(ks[int(0.025 * len(ks))], 3),
            round(ks[int(0.975 * len(ks)) - 1], 3),
        ]

    out = {}
    frames = {
        "all": list(ref),
        "random_base": [a for a in ref if ref[a]["core_sample"] == "True"],
        "enriched_random_base": [
            a for a in ref if ref[a]["core_sample"] == "True" and acc[a]["P"] != ""
        ],
    }
    for nm, S in frames.items():
        P = [
            (sr[a]["prior_label"], sr[a]["rereview_label"])
            for a in S
            if a in sr and sr[a]["prior_label"] in L and (sr[a]["rereview_label"] in L)
        ]
        d = [a for a in S if a in sr and sr[a]["prior_label"] != ref[a]["human_label"]]
        out[nm] = {
            "accounts": len(S),
            "double_rated": sum((a in sr for a in S)),
            "single_rated": sum((a not in sr for a in S)),
            "determinate_pairs": len(P),
            "kappa3": round(kap(P), 3),
            "kappa3_CI95": ci(P, False),
            "kappa2": round(kap(P, True), 3),
            "kappa2_CI95": ci(P, True),
            "final_differs_from_first_rating": len(d),
            "across_Benign_boundary": sum(
                (
                    (sr[a]["prior_label"] == "Benign")
                    != (ref[a]["human_label"] == "Benign")
                    for a in d
                )
            ),
        }
    agreed = [a for a in sr if sr[a]["prior_label"] == sr[a]["rereview_label"]]
    out["final_label_source"] = {
        "agreed": len(agreed),
        "agreed_Unknown": sum((sr[a]["prior_label"] == "Unknown" for a in agreed)),
        "joint_decision": len(sr) - len(agreed),
        "single_rating": len(ref) - len(sr),
    }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    PKG = parser.parse_args().package
    expected = json.loads(
        (
            Path(__file__).resolve().parents[1] / "reported/reference_checks.json"
        ).read_bytes()
    )
    results = compare()
    results["agreement"] = agreement()
    results["selectivity"] = selectivity()
    for k, v in results.items():
        if expected[k] != v:
            raise ValueError(k)
    print(
        "Verified reference agreement, initial ratings, vote pairs, histograms and edit selectivity."
    )
