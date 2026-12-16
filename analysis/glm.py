import collections
import csv
import gzip
import itertools

import numpy as np

SEED, BOOT = 20261201, 10000
LABELS = ("Benign", "Likely Malicious", "Malicious")
COND = ("W", "C2", "P", "C4", "C5", "F", "G")
DECODE = dict(zip("BLM", LABELS))


def read_history(path, ids):
    hist = collections.defaultdict(lambda: collections.defaultdict(list))
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            c, a = row["condition"], row["study_id"]
            if (
                a not in ids
                or c not in COND
                or row["label"] not in LABELS
                or row["temperature"] not in {"0.0", "0.3", "0.5", "0.7", "1.0"}
            ):
                raise ValueError("Unexpected GLM-5.3 response")
            seq = hist[c][a]
            if int(row["ordinal"]) != len(seq) + 1:
                raise ValueError("Invalid within-condition response order")
            seq.append(row)
    return hist


def weights(n, resample):
    if not resample:
        return np.ones((1, n), dtype=np.float32)
    rng = np.random.default_rng(SEED)
    draws = np.empty((BOOT, n), dtype=np.float32)
    for i in range(BOOT):
        draws[i] = np.bincount(rng.integers(0, n, n), minlength=n)
    return draws


def estimates(rows, hist, Wt):
    by_id = {r["study_id"]: r for r in rows}
    ids = list(by_id)
    N = len(ids)
    idx = {a: i for i, a in enumerate(ids)}
    ver = {
        a: {
            c: next(
                (
                    r["label"]
                    for r in reversed(hist[c].get(a, []))
                    if r["temperature"] == "0.3"
                ),
                "",
            )
            for c in COND
        }
        for a in ids
    }
    lab = {c: np.array([ver[a][c] for a in ids]) for c in COND}
    has = {c: lab[c] != "" for c in COND}
    flag = {c: has[c] & (lab[c] != "Benign") for c in COND}
    ben = {c: lab[c] == "Benign" for c in COND}

    temp = {}
    for c in ("W", "P"):
        five = [
            a for a, v in hist[c].items() if len({r["temperature"] for r in v}) == 5
        ]
        L = {a: {r["temperature"]: r["label"] for r in hist[c][a]} for a in five}
        ts = ["0.0", "0.3", "0.5", "0.7", "1.0"]
        temp[c] = {
            "accounts_with_all_five": len(five),
            "pairwise_disagreement": {
                f"{x}-{y}": round(sum(L[a][x] != L[a][y] for a in five) / len(five), 4)
                for x, y in itertools.combinations(ts, 2)
            },
            "flagged_share_by_temperature": {
                t: round(sum(L[a][t] != "Benign" for a in five) / len(five), 4)
                for t in ts
            },
        }

    rep = {}
    for c in ("W", "P"):
        share = np.full(N, np.nan)
        for a, v in hist[c].items():
            ex = [r["label"] for r in v if r["temperature"] != "0.3"]
            if ex:
                share[idx[a]] = np.mean([x == "Benign" for x in ex])
        rep[c] = share
    hasrep = {c: ~np.isnan(rep[c]) for c in rep}

    c2first = {}
    for a, v in hist["C2"].items():
        v03 = [r for r in v if r["temperature"] == "0.3"]
        if len(v03) > 1:
            c2first[a] = v03[0]["label"]

    acc = {
        a: {
            c: DECODE[by_id[a][c + "_label"]]
            for c in ("W", "C2", "Wr", "P", "C4", "Pr")
        }
        for a in ids
    }
    repr_check = {}
    for c in ("W", "P"):
        S = hasrep[c]
        ds = np.array([acc[a][c] != "Benign" for a in ids])
        repr_check[c] = {
            "repeat_accounts": int(S.sum()),
            "glm_flag_share_in_subset": round(float(flag[c][S].mean()), 4),
            "glm_flag_share_outside": round(float(flag[c][~S & has[c]].mean()), 4),
            "deepseek_flag_share_in_subset": round(float(ds[S].mean()), 4),
            "deepseek_flag_share_outside": round(float(ds[~S].mean()), 4),
        }
    repr_check["W_and_P_repeat_overlap"] = int((hasrep["W"] & hasrep["P"]).sum())

    def f32(x):
        return np.nan_to_num(np.asarray(x, dtype=np.float32))

    def rel(S, B):
        S = S.astype(bool)
        return float((S & B).sum() / S.sum()), (Wt @ f32(S & B)) / (Wt @ f32(S))

    def reprel(S, c):
        m = S.astype(bool) & hasrep[c]
        r = np.where(m, rep[c], 0.0)
        return float(r[m].mean()), (Wt @ f32(r)) / (Wt @ f32(m)), int(m.sum())

    def ci(x):
        return np.asarray(x, dtype=float)

    def pack(pt, bs):
        return {"point": round(pt, 6), "CI95": ci(bs)}

    vW = has["W"]
    res = {
        "frame": N,
        "W_labelled": int(vW.sum()),
        "distributions": {
            c: {l: int((lab[c] == l).sum()) for l in LABELS} for c in COND
        },
        "flagged": {c: int(flag[c].sum()) for c in COND},
        "temperature_response": temp,
        "repeat_subsets": repr_check,
    }

    SW, SP, SF = flag["W"] & has["C2"], flag["P"], flag["F"]
    eW, beW = rel(SW, ben["C2"])
    rW, brW, nW = reprel(SW, "W")
    eP, beP = rel(SP, ben["C5"])
    rP, brP, nP = reprel(SP, "P")
    e4, be4 = rel(SP, ben["C4"])
    eF, beF = rel(SF, ben["G"])
    res["own_flagged"] = {
        "profile": {
            "flagged": int(SW.sum()),
            "edit_release": pack(eW, beW),
            "repeat_release": pack(rW, brW),
            "repeat_n": nW,
            "net": pack(eW - rW, beW - brW),
        },
        "enriched": {
            "flagged": int(SP.sum()),
            "edit_release": pack(eP, beP),
            "repeat_release": pack(rP, brP),
            "repeat_n": nP,
            "net": pack(eP - rP, beP - brP),
        },
        "full_bundle_C4": {
            "edit_release": pack(e4, be4),
            "net": pack(e4 - rP, be4 - brP),
        },
        "placebo_raw": {"flagged": int(SF.sum()), "edit_release": pack(eF, beF)},
    }
    res["differences"] = {
        "net_enriched_minus_profile": pack(
            (eP - rP) - (eW - rW), (beP - brP) - (beW - brW)
        ),
        "raw_enriched_minus_profile": pack(eP - eW, beP - beW),
        "raw_placebo_minus_real": pack(eF - eP, beF - beP),
        "raw_placebo_minus_profile": pack(eF - eW, beF - beW),
        "net_full_bundle_minus_profile": pack(
            (e4 - rP) - (eW - rW), (be4 - brP) - (beW - brW)
        ),
        "net_full_bundle_minus_matched": pack(e4 - eP, be4 - beP),
    }

    R = hasrep["W"] & hasrep["P"]
    sub = {}
    for name, S, B, c in (
        ("profile", SW & R, ben["C2"], "W"),
        ("enriched", SP & R, ben["C5"], "P"),
    ):
        e = float((S & B).sum() / S.sum())
        r = float(rep[c][S].mean())
        sub[name] = {
            "flagged": int(S.sum()),
            "edit_release": round(e, 6),
            "repeat_release": round(r, 6),
            "net": round(e - r, 6),
        }

    def subnet(S, B, c):
        m = S & R
        r = np.where(m, rep[c], 0.0)
        return (Wt @ f32(m & B)) / (Wt @ f32(m)) - (Wt @ f32(r)) / (Wt @ f32(m))

    bsub = subnet(SP, ben["C5"], "P") - subnet(SW, ben["C2"], "W")
    sub["net_difference"] = pack(sub["enriched"]["net"] - sub["profile"]["net"], bsub)
    res["common_repeat_subset_check"] = sub

    SS = SW & SP
    eWs, beWs = rel(SS, ben["C2"])
    rWs, brWs, nWs = reprel(SS, "W")
    ePs, bePs = rel(SS, ben["C5"])
    rPs, brPs, nPs = reprel(SS, "P")
    res["shared_flagged"] = {
        "n": int(SS.sum()),
        "profile": {
            "edit_release": round(eWs, 6),
            "repeat_release": round(rWs, 6),
            "repeat_n": nWs,
            "net": round(eWs - rWs, 6),
        },
        "enriched": {
            "edit_release": round(ePs, 6),
            "repeat_release": round(rPs, 6),
            "repeat_n": nPs,
            "net": round(ePs - rPs, 6),
        },
        "net_difference": pack(
            (ePs - rPs) - (eWs - rWs), (bePs - brPs) - (beWs - brWs)
        ),
        "share_of_profile_flags": round(float(SS.sum() / SW.sum()), 4),
        "share_of_enriched_flags": round(float(SS.sum() / SP.sum()), 4),
    }

    def segment(S):
        point, _, n = reprel(S, "W")
        return {"n": int(S.sum()), "repeat_Benign_pct": 100 * point, "repeat_n": n}

    res["flag_overlap"] = {
        "profile_only": segment(flag["W"] & ~flag["P"]),
        "both": segment(flag["W"] & flag["P"]),
        "enriched_only": {"n": int((flag["P"] & ~flag["W"]).sum())},
    }

    def removal(a, b, mask):
        pt = 1 - (flag[b] & mask).sum() / (flag[a] & mask).sum()
        bs = 1 - (Wt @ f32(flag[b] & mask)) / (Wt @ f32(flag[a] & mask))
        return float(pt), bs

    allv = has["W"] & has["C2"]
    rmW, brmW = removal("W", "C2", allv)
    ones = np.ones(N, bool)
    rmP, brmP = removal("P", "C5", ones)
    rm4, _ = removal("P", "C4", ones)
    rmF, brmF = removal("F", "G", ones)
    res["flags_removed_all_accounts"] = {
        "profile": pack(rmW, brmW),
        "enriched": pack(rmP, brmP),
        "full_bundle_C4": round(rm4, 6),
        "placebo": pack(rmF, brmF),
        "enriched_minus_profile": pack(rmP - rmW, brmP - brmW),
        "placebo_minus_real": pack(rmF - rmP, brmF - brmP),
        "placebo_recovers_share_of_reduction": round((rmW - rmF) / (rmW - rmP), 4),
        "placebo_recovers_CI95": ci((brmW - brmF) / (brmW - brmP)),
    }
    res["placebo_recovers_share_of_raw_release_reduction"] = round(
        (eW - eF) / (eW - eP), 4
    )

    mP = hasrep["P"]
    alt = {}
    for a, v in hist["P"].items():
        ex = [r["label"] for r in v if r["temperature"] != "0.3"]
        if ex:
            alt[a] = ex[0]
    chg_rep = np.mean([alt[a] != ver[a]["P"] for a in alt])
    chg_shuf = float((lab["F"] != lab["P"])[mP].mean())
    res["shuffling_vs_repeat_on_P_repeat_subset"] = {
        "n": int(mP.sum()),
        "label_change_P_to_F": round(chg_shuf, 4),
        "label_change_P_to_first_repeat": round(float(chg_rep), 4),
    }

    pairs = [(c2first[a], ver[a]["C2"]) for a in c2first]
    SWd = [a for a in c2first if flag["W"][idx[a]]]
    res["C2_duplicate_responses"] = {
        "accounts": len(pairs),
        "label_change": round(np.mean([x != y for x, y in pairs]), 4),
        "flag_change": round(
            np.mean([(x == "Benign") != (y == "Benign") for x, y in pairs]), 4
        ),
        "W_flagged_with_duplicate": len(SWd),
        "release_with_first_response": round(
            np.mean([c2first[a] == "Benign" for a in SWd]), 6
        ),
        "release_with_selected_response": round(
            np.mean([ver[a]["C2"] == "Benign" for a in SWd]), 6
        ),
    }

    ndiff = np.array([int(by_id[a]["placebo_fields_changed"]) for a in ids])
    strata = {}
    for lo, hi, name in ((0, 0, "0"), (1, 4, "1-4"), (5, 8, "5-8"), (9, 12, "9-12")):
        m = (ndiff >= lo) & (ndiff <= hi)
        fF, fP = SF & m, SP & m
        strata[name] = {
            "n": int(m.sum()),
            "placebo_flagged": int(fF.sum()),
            "placebo_released": int((fF & ben["G"]).sum()),
            "real_flagged": int(fP.sum()),
            "real_released": int((fP & ben["C5"]).sum()),
            "release_placebo": round(float((fF & ben["G"]).sum() / fF.sum()), 4),
            "release_real": round(float((fP & ben["C5"]).sum() / fP.sum()), 4),
            "diff": pack(
                float(
                    (fF & ben["G"]).sum() / fF.sum() - (fP & ben["C5"]).sum() / fP.sum()
                ),
                (Wt @ f32(fF & ben["G"])) / (Wt @ f32(fF))
                - (Wt @ f32(fP & ben["C5"])) / (Wt @ f32(fP)),
            ),
        }
    res["placebo_dose"] = strata

    dv = {
        c: np.array([DECODE[by_id[a][c + "_votes"][1]] for a in ids])
        for c in ("W", "C2", "Wr", "P", "Pr", "C5", "C4", "F", "G")
    }
    dfl = {c: dv[c] != "Benign" for c in dv}
    db = {c: dv[c] == "Benign" for c in dv}

    def drel(S, B):
        return float((S & B).sum() / S.sum()), (Wt @ f32(S & B)) / (Wt @ f32(S))

    a1, b1 = drel(dfl["W"], db["C2"])
    a2, b2 = drel(dfl["W"], db["Wr"])
    a3, b3 = drel(dfl["P"], db["C5"])
    a4, b4 = drel(dfl["P"], db["Pr"])
    a5, b5 = drel(dfl["F"], db["G"])
    a6, b6 = drel(dfl["Pr"], db["C5"])
    a7, b7 = drel(dfl["P"], db["C4"])
    dS = dfl["W"] & dfl["P"]
    s1, t1 = drel(dS, db["C2"])
    s2, t2 = drel(dS, db["Wr"])
    s3, t3 = drel(dS, db["C5"])
    s4, t4 = drel(dS, db["Pr"])
    res["deepseek_temperature_03"] = {
        "flagged": {c: int(dfl[c].sum()) for c in ("W", "P", "F")},
        "profile": {
            "edit_release": round(a1, 6),
            "rerun_release": round(a2, 6),
            "net": pack(a1 - a2, b1 - b2),
        },
        "enriched": {
            "edit_release": round(a3, 6),
            "rerun_release": round(a4, 6),
            "net": pack(a3 - a4, b3 - b4),
        },
        "net_difference": pack((a3 - a4) - (a1 - a2), (b3 - b4) - (b1 - b2)),
        "full_bundle": {
            "edit_release": round(a7, 6),
            "rerun_release": round(a4, 6),
            "net": pack(a7 - a4, b7 - b4),
            "net_minus_profile": pack((a7 - a4) - (a1 - a2), (b7 - b4) - (b1 - b2)),
        },
        "shared": {
            "n": int(dS.sum()),
            "net_difference": pack((s3 - s4) - (s1 - s2), (t3 - t4) - (t1 - t2)),
        },
        "placebo_raw": round(a5, 6),
        "real_raw_P": round(a3, 6),
        "real_raw_Pr": round(a6, 6),
        "placebo_minus_real_P": pack(a5 - a3, b5 - b3),
    }

    L5 = {
        c: np.array([acc[a][c] for a in ids])
        for c in ("W", "C2", "Wr", "P", "C4", "Pr")
    }
    f5 = {c: L5[c] != "Benign" for c in L5}
    b5 = {c: L5[c] == "Benign" for c in L5}
    q1, r1 = drel(f5["W"], b5["C2"])
    q2, r2 = drel(f5["W"], b5["Wr"])
    q3, r3 = drel(f5["P"], b5["C4"])
    q4, r4 = drel(f5["P"], b5["Pr"])
    res["deepseek_five_vote_full_bundle"] = {
        "net": pack(q3 - q4, r3 - r4),
        "profile_net": round(q1 - q2, 6),
        "net_minus_profile": pack((q3 - q4) - (q1 - q2), (r3 - r4) - (r1 - r2)),
    }

    res["cross_model"] = {
        c: {
            "glm_flagged": int(flag[c].sum()),
            "deepseek5_flagged": int(sum(acc[a][c] != "Benign" for a in ids)),
            "both": int(
                sum(flag[c][i] and acc[a][c] != "Benign" for i, a in enumerate(ids))
            ),
        }
        for c in ("W", "P")
    }

    def moves(a, b, mask):
        m = mask & has[a] & has[b]
        return {
            "flagged_to_Benign": int((flag[a] & ben[b] & m).sum()),
            "Benign_to_flagged": int((ben[a] & flag[b] & m).sum()),
            "Benign_before": int((ben[a] & m).sum()),
            "Benign_to_flagged_share": round(
                float((ben[a] & flag[b] & m).sum() / (ben[a] & m).sum()), 4
            ),
        }

    res["edit_direction"] = {
        "profile_W_to_C2": moves("W", "C2", ones),
        "enriched_P_to_C5": moves("P", "C5", ones),
        "placebo_F_to_G": moves("F", "G", ones),
    }
    dsrm = {
        k: round(float(1 - dfl[b].sum() / dfl[a].sum()), 6)
        for k, (a, b) in {
            "profile": ("W", "C2"),
            "enriched": ("P", "C5"),
            "placebo": ("F", "G"),
            "full_bundle": ("P", "C4"),
        }.items()
    }
    res["deepseek_temperature_03"]["flags_removed_all_accounts"] = dsrm
    return res


def resolve(value, historical, path=""):
    if isinstance(value, dict):
        return {k: resolve(v, historical, path + "/" + k) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        series = (
            value
            if historical is None
            else historical[path.lstrip("/").replace("/", ".")]
        )
        if series.shape != (BOOT,) or not np.all(np.isfinite(series)):
            raise ValueError("Invalid bootstrap series at " + path)
        return [round(float(x), 6) for x in np.percentile(series, [2.5, 97.5])]
    return value


def summarize_glm(frame, data_dir, resample=False):
    hist = read_history(
        data_dir / "glm53_responses.csv.gz", {r["study_id"] for r in frame}
    )

    def run(fresh):
        return estimates(frame, hist, weights(len(frame), fresh))

    with np.load(data_dir / "glm53_bootstrap.npz", allow_pickle=False) as archive:
        result = resolve(run(False), archive)
    if resample:
        result["independent_account_bootstrap"] = resolve(run(True), None)
    return result
