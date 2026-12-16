import csv


def table5(frame, effects, glm):
    net, placebo = effects["net"], effects["placebo"]
    one = glm["deepseek_temperature_03"]
    own = glm["own_flagged"]
    diff = glm["differences"]
    result = []

    def row(name, unit, five, single, second):
        record = {"measure": name, "unit": unit}
        for k, v in zip(
            ("deepseek_five", "deepseek_single", "glm53_single"), (five, single, second)
        ):
            if isinstance(v, dict):
                point = v["point"] if "point" in v else v["estimate"]
                low, high = v["CI95"]
            else:
                point, low, high = v, None, None
            if v is None:
                record[k] = record[k + "_low95"] = record[k + "_high95"] = None
                continue
            scale = 1 if unit == "accounts" else 100
            record[k] = point * scale
            record[k + "_low95"] = low * scale if low is not None else None
            record[k + "_high95"] = high * scale if high is not None else None
        result.append(record)

    flagged = {
        c: sum(r[c + "_label"] != "B" for r in frame)
        for c in ("W", "P", "F", "C2", "C4", "C5", "G")
    }
    for c in ("W", "P", "F"):
        row(
            "Flagged " + c, "accounts", flagged[c], one["flagged"][c], glm["flagged"][c]
        )
    for title, arm, second_arm, edit, group in (
        ("Profile-only", "profile", "profile", "profile_own_edit", "profile_own"),
        (
            "Matched enriched",
            "enriched",
            "enriched",
            "enriched_own_edit",
            "enriched_own",
        ),
        (
            "Full enriched",
            "full_bundle",
            "full_bundle_C4",
            "fullbundle_edit",
            "enriched_fullbundle_own",
        ),
    ):
        rerun = "profile" if arm == "profile" else "enriched"
        row(
            title + " edit release",
            "percent",
            net[edit]["estimate"],
            one[arm]["edit_release"],
            own[second_arm]["edit_release"]["point"],
        )
        row(
            title + " repeat release",
            "percent",
            net[rerun + "_own_rerun"]["estimate"],
            one[arm]["rerun_release"],
            own[rerun]["repeat_release"]["point"],
        )
        row(
            title + " net release",
            "percentage points",
            net[group]["estimate"],
            one[arm]["net"]["point"],
            own[second_arm]["net"]["point"],
        )
    row(
        "Matched minus profile net",
        "percentage points",
        net["own_enriched_minus_profile"],
        one["net_difference"],
        diff["net_enriched_minus_profile"],
    )
    row(
        "Matched minus profile on common repeats",
        "percentage points",
        None,
        None,
        glm["common_repeat_subset_check"]["net_difference"],
    )
    row(
        "Full minus profile net",
        "percentage points",
        glm["deepseek_five_vote_full_bundle"]["net_minus_profile"],
        one["full_bundle"]["net_minus_profile"],
        diff["net_full_bundle_minus_profile"],
    )
    row(
        "Flagged by both",
        "accounts",
        sum(r["W_label"] != "B" and r["P_label"] != "B" for r in frame),
        one["shared"]["n"],
        glm["shared_flagged"]["n"],
    )
    row(
        "Matched minus profile net on shared flags",
        "percentage points",
        net["shared_enriched_minus_profile"],
        one["shared"]["net_difference"],
        glm["shared_flagged"]["net_difference"],
    )
    for title, pre, post, key, gkey in (
        ("Profile", "W", "C2", "profile", "profile"),
        ("Matched", "P", "C5", "enriched", "enriched"),
        ("Full", "P", "C4", "full_bundle", "full_bundle_C4"),
        ("Placebo", "F", "G", "placebo", "placebo"),
    ):
        g = glm["flags_removed_all_accounts"][gkey]
        row(
            title + " flags removed",
            "percent",
            1 - flagged[post] / flagged[pre],
            one["flags_removed_all_accounts"][key],
            g["point"] if isinstance(g, dict) else g,
        )
    row(
        "Placebo release",
        "percent",
        placebo["placebo_raw"]["estimate"],
        one["placebo_raw"],
        own["placebo_raw"]["edit_release"]["point"],
    )
    row(
        "Placebo minus own-value release",
        "percentage points",
        placebo["placebo_minus_real_raw"],
        one["placebo_minus_real_P"],
        diff["raw_placebo_minus_real"],
    )
    return result


def save_tables(out, result):
    def write(name, entries):
        with (out / name).open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, entries[0].keys())
            writer.writeheader()
            writer.writerows(entries)

    out.mkdir(parents=True, exist_ok=True)
    write(
        "table_S3.csv",
        [
            {
                "pair": pair,
                **{
                    k: item[k]
                    for k in (
                        "n",
                        "changed",
                        "changed_pct",
                        "toward_Benign",
                        "toward_Malicious",
                    )
                },
            }
            for pair, item in result["protocol_transitions"].items()
        ],
    )
    for key in (
        "table_4",
        "table_5",
        "table_6_vote_ranking",
        "table_6_aggregate_label",
        "table_7",
        "table_S4",
        "table_S14",
        "table_S15",
        "table_S17",
        "table_S23",
        "table_S24",
        "table_S25",
    ):
        write(key + ".csv", result[key])
    write("table_S27.csv", result["table_S27"])
    glm = result["glm53"]
    temperatures = []
    for c, series in glm["temperature_response"].items():
        for k in ("pairwise_disagreement", "flagged_share_by_temperature"):
            temperatures.extend(
                {
                    "condition": c,
                    "n_complete": series["accounts_with_all_five"],
                    "measure": k,
                    "temperatures": t,
                    "percent": 100 * v,
                }
                for t, v in series[k].items()
            )
    write("table_S32.csv", temperatures)
    write(
        "table_S33.csv",
        [
            {
                "fields_changed": k,
                **{key: val for key, val in cell.items() if key != "diff"},
                "difference_pp": 100 * cell["diff"]["point"],
                "low95_pp": 100 * cell["diff"]["CI95"][0],
                "high95_pp": 100 * cell["diff"]["CI95"][1],
            }
            for k, cell in glm["placebo_dose"].items()
        ],
    )
    write(
        "table_S12.csv",
        [
            {
                "pair": pair,
                "test": test,
                "n": entry["n"],
                "statistic": entry[test].get(
                    "statistic", entry[test].get("statistic_min_discordant")
                ),
                "log10_p": entry[test]["log10_p"],
                "holm_log10_p": entry[test]["holm_log10_p"],
            }
            for pair, entry in result["paired_tests"].items()
            for test in ("mcnemar", "stuart_maxwell", "bowker")
        ],
    )


def placebo_rows(placebo, reference):
    w = reference["deepseek"]["enriched_base"]["W"]
    rank, label = [], []
    for c, entry in placebo["conditions"].items():
        pos = entry["reference_risk_vote_histogram"]
        neg = entry["reference_Benign_vote_histogram"]
        p, n = sum(pos), sum(neg)
        auc = sum(k * (sum(neg[:i]) + 0.5 * neg[i]) for i, k in enumerate(pos)) / (
            p * n
        )
        op = entry["aggregate_operating_point"]
        j = op["tp"] / p - op["fp"] / n
        if (
            (p, n) != (w["positive"], w["negative"])
            or abs(auc - entry["auc"]) > 1e-6
            or abs(j - op["youden_j"]) > 1e-6
            or abs(auc - w["auc"] - entry["auc_minus_W"]) > 1e-6
            or abs(j - w["youden_j"] - entry["j_minus_W"]) > 1e-6
        ):
            raise ValueError("Placebo reference")
        rank.append(
            {
                "frame": "enriched_base_147",
                "condition": c,
                "zero_votes": pos[0] + neg[0],
                "auc": auc,
                "auc_minus_W": auc - w["auc"],
                "archived_difference_low95": entry["auc_minus_W_bootstrap95"][0],
                "archived_difference_high95": entry["auc_minus_W_bootstrap95"][1],
                "archived_low95": None,
                "archived_high95": None,
            }
        )
        label.append(
            {
                "frame": "enriched_base",
                "condition": c,
                "TPR": op["tp"] / p,
                "FPR": op["fp"] / n,
                "J": j,
                "balanced_accuracy": (1 + j) / 2,
                "J_minus_W": j - w["youden_j"],
                "archived_low95": None,
                "archived_high95": None,
                "archived_difference_low95": entry["j_minus_W_bootstrap95"][0],
                "archived_difference_high95": entry["j_minus_W_bootstrap95"][1],
            }
        )
    return rank, label


def after_enriched_P(rows, frame, extra):
    i = next(
        i for i, v in enumerate(rows) if v["frame"] == frame and v["condition"] == "P"
    )
    return rows[: i + 1] + extra + rows[i + 1 :]


def additional_tables(
    frame, effects, design, model, reference, checks, archive, overlap, units, placebo
):
    t5, t6, t8, t11, t15, hist = [], [], [], [], [], []
    for key, arm, entry in (
        ("C2", "profile", "C2_profile_only"),
        ("C4", "joint", "C4_enriched"),
    ):
        for group, counts in design["vote_stratified"][entry].items():
            own = design["sensitivity"]["all"][key]["own_initial_flagged"]
            q = units["profile_units" if key == "C2" else "bundle_units"]
            t5.append(
                {
                    "arm": arm,
                    "group": group,
                    **counts,
                    "any_change": own["changed"] if group == "all" else None,
                    "units_q25": q[0] if group == "all" else None,
                    "units_median": q[1] if group == "all" else None,
                    "units_q75": q[2] if group == "all" else None,
                }
            )
    for group in ("own", "allfive", "benignvote", "shared", "both5"):
        arms = [("profile", "W", "C2", "Wr"), ("enriched", "P", "C5", "Pr")]
        if group == "own":
            arms.append(("joint", "P", "C4", "Pr"))
        for arm, base, edit, repeat in arms:
            own = [r for r in frame if r[base + "_label"] != "B"]
            selected = {
                "own": own,
                "allfive": [r for r in own if "B" not in r[base + "_votes"]],
                "benignvote": [r for r in own if "B" in r[base + "_votes"]],
                "shared": [r for r in own if "B" not in (r["W_label"], r["P_label"])],
                "both5": [r for r in own if "B" not in r["W_votes"] + r["P_votes"]],
            }[group]
            a, b = (
                sum(r[k + "_label"] == "B" for r in selected) for k in (edit, repeat)
            )
            name = "enriched_fullbundle_own" if arm == "joint" else arm + "_" + group
            effect = effects["composition" if group == "both5" else "net"][name]
            if abs((a - b) / len(selected) - effect["estimate"]) > 1e-9:
                raise ValueError("Table 4 denominator")
            t6.append(
                {
                    "group": group,
                    "arm": arm,
                    "flagged": len(selected),
                    "edit_Benign": a,
                    "repeat_Benign": b,
                    "net_pp": 100 * effect["estimate"],
                    "low95": 100 * effect["CI95"][0],
                    "high95": 100 * effect["CI95"][1],
                }
            )
        if group != "benignvote":
            diff = (
                effects["composition"]["difference_both5"]
                if group == "both5"
                else effects["net"][group + "_enriched_minus_profile"]
            )
            t6.append(
                {
                    "group": group,
                    "arm": "enriched_minus_profile",
                    "net_pp": 100 * diff["estimate"],
                    "low95": 100 * diff["CI95"][0],
                    "high95": 100 * diff["CI95"][1],
                }
            )
    for arm, pre, post in (
        ("profile", "Wr", "C2"),
        ("real", "Pr", "C5"),
        ("placebo", "F", "G"),
        ("placebo_minus_real", None, None),
        ("placebo_minus_profile", None, None),
        ("real_minus_profile", None, None),
    ):
        record = {"arm": arm}
        if pre:
            for k, c in (("before", pre), ("after", post)):
                record["flags_" + k] = sum(r[c + "_label"] != "B" for r in frame)
                record["votes_" + k] = sum(
                    5 - r[c + "_votes"].count("B") for r in frame
                )
            record["released"] = sum(
                r[pre + "_label"] != "B" and r[post + "_label"] == "B" for r in frame
            )
        for metric in ("raw", "vote_mass"):
            x = effects["placebo"][arm + "_" + metric]
            record.update(
                {
                    metric: 100 * x["estimate"],
                    metric + "_low95": 100 * x["CI95"][0],
                    metric + "_high95": 100 * x["CI95"][1],
                }
            )
        t8.append(record)
    for label, item in checks["vote_histograms"].items():
        name, condition = label.split("/")
        group = "base" if name == "base_296" else "enriched_base"
        c = {"S": "A1", "W_J": "C2", "P_J": "C4", "C_5": "C5"}.get(condition, condition)
        source = archive["final_reference"]["frames"][group]["conditions"][c]
        auc = reference["deepseek"][group][c]["auc"]
        if round(auc, 4) != item["auc"]:
            raise ValueError(label)
        for cls in ("reference_risk", "reference_Benign"):
            if item[cls] != source[cls + "_vote_histogram"]:
                raise ValueError("Reference votes")
            hist.append(
                {
                    "frame": name,
                    "condition": condition,
                    "class": cls,
                    **{f"votes_{k}": v for k, v in enumerate(item[cls])},
                }
            )
        t11.append(
            {
                "frame": name,
                "condition": condition,
                "zero_votes": item["reference_risk"][0] + item["reference_Benign"][0],
                "auc": auc,
                "auc_minus_W": auc - reference["deepseek"][group]["W"]["auc"],
                "archived_difference_low95": source.get(
                    "auc_minus_W_bootstrap95", [None, None]
                )[0],
                "archived_difference_high95": source.get(
                    "auc_minus_W_bootstrap95", [None, None]
                )[1],
                "archived_low95": source["auc_bootstrap95"][0],
                "archived_high95": source["auc_bootstrap95"][1],
            }
        )
    for key in ("R05", "R08", "R06", "R07", "R10", "W", "v10.1", "S"):
        run = {"S": "A1", "v10.1": "swapped"}.get(key, key)
        count = model[run]["flagged"]
        trimmed = count - overlap["excluded_flagged"][key]
        if key in ("S", "W"):
            s = archive["final_reference"]["frames"]["base"]["conditions"][run]
            op = s["aggregate_operating_point"]
            vals = (
                op["tpr"],
                op["fpr"],
                op["youden_j"],
                *s["j_bootstrap95"],
                s["auc"],
                *s["auc_bootstrap95"],
            )
        else:
            s = archive["multi_model"]["conditions"][key]
            vals = (
                s["TPR"],
                s["FPR"],
                s["J"],
                *s["J_CI95"],
                s["vote_AUC"],
                *s["AUC_CI95"],
            )
        t15.append(
            {
                "run": key,
                "flagged_13020": count,
                "flagged_13018": trimmed,
                **dict(
                    zip(
                        [
                            "archived_" + k
                            for k in (
                                "TPR",
                                "FPR",
                                "J",
                                "J_low",
                                "J_high",
                                "auc",
                                "auc_low",
                                "auc_high",
                            )
                        ],
                        vals,
                    )
                ),
            }
        )
    rank, label = placebo_rows(placebo, reference)
    tables = reference_tables(archive["final_reference"], reference)
    tables["table_6_aggregate_label"] = after_enriched_P(
        tables["table_6_aggregate_label"], "enriched_base", label
    )
    return {
        **tables,
        "table_S17": t5,
        "table_4": sorted(
            t6,
            key=lambda v: (
                ("own", "allfive", "benignvote", "shared", "both5").index(v["group"]),
                ("profile", "enriched", "enriched_minus_profile", "joint").index(
                    v["arm"]
                ),
            ),
        ),
        "table_S14": t8,
        "table_6_vote_ranking": after_enriched_P(t11, "enriched_base_147", rank),
        "table_7": t15,
        "table_S27": hist,
    }


def reference_tables(data, reference):
    rows = {
        k: []
        for k in ("table_6_aggregate_label", "table_S23", "table_S24", "table_S25")
    }
    for group, complete in (("base", "all"), ("enriched_base", "enriched")):
        for c, record in data["frames"][group]["conditions"].items():
            s = reference["deepseek"][group][c]
            op = record["aggregate_operating_point"]
            rows["table_6_aggregate_label"].append(
                {
                    "frame": group,
                    "condition": c,
                    "TPR": op["tp"] / s["positive"],
                    "FPR": op["fp"] / s["negative"],
                    "J": s["youden_j"],
                    "balanced_accuracy": s["balanced_accuracy"],
                    "J_minus_W": s["youden_j"]
                    - reference["deepseek"][group]["W"]["youden_j"],
                    "archived_low95": record["j_bootstrap95"][0],
                    "archived_high95": record["j_bootstrap95"][1],
                    "archived_difference_low95": record.get(
                        "j_minus_W_bootstrap95", [None, None]
                    )[0],
                    "archived_difference_high95": record.get(
                        "j_minus_W_bootstrap95", [None, None]
                    )[1],
                }
            )
            flags = {"frame": group, "condition": c}
            for frame, tag in ((complete, "complete"), (group, "random")):
                ref = data["validity"][frame][c]
                m = ref["matrix_reference_rows_model_columns"]
                n = sum(map(sum, m))
                agree = sum(m[k][k] for k in range(3))
                totals = list(map(sum, m))
                columns = list(map(sum, zip(*m)))
                chance = sum(a * b for a, b in zip(totals, columns)) / n**2
                kappa = (agree / n - chance) / (1 - chance)
                f1 = sum(2 * m[i][i] / (totals[i] + columns[i]) for i in range(3)) / 3
                tp = sum(sum(r[1:]) for r in m[1:])
                fp = sum(m[0][1:])
                if abs(kappa - ref["kappa"]) > 1e-6 or abs(f1 - ref["macro_F1"]) > 1e-6:
                    raise ValueError("Reference matrix")
                flags[tag + "_risk_flagged"] = tp
                flags[tag + "_Benign_flagged"] = fp
                rows["table_S24"].append(
                    {
                        "frame": frame,
                        "condition": c,
                        "n": n,
                        "agreement": agree,
                        "constant_Benign": totals[0],
                        "kappa": kappa,
                        "macro_F1": f1,
                        "TP": tp,
                        "FP": fp,
                        "risk": n - totals[0],
                        "Benign": totals[0],
                        "precision": tp / (tp + fp),
                    }
                )
            rows["table_S23"].append(flags)
        for frame in (group, complete):
            for pair, q in data["release"][frame].items():
                base = q["reference_risk"]
                w = q.get("weighted_risk") or {}
                num = base["initial_flags_to_Benign"]["count"]
                den = base["flagged_before"]
                rows["table_S25"].append(
                    {
                        "frame": frame,
                        "pair": pair,
                        "flagged": den,
                        "released": num,
                        "release_pct": 100 * num / den,
                        "archived_low95_pct": q["risk_ci_pct"][0],
                        "archived_high95_pct": q["risk_ci_pct"][1],
                        "archived_weighted_fraction": w.get("estimate"),
                        "archived_weighted_se": w.get("standard_error"),
                        "flagged_after": base["flagged_after"],
                    }
                )
    rows["table_S24"] = [
        v for v in rows["table_S24"] if v["frame"] in ("base", "enriched_base")
    ]
    order = ("base", "enriched_base", "all", "enriched")
    pairs = ("W-C2", "W-A1", "W-P", "P-C4", "P-C5", "W-C4")
    rows["table_S25"] = sorted(
        (
            v
            for v in rows["table_S25"]
            if v["pair"] != "W-A1" or v["frame"] in ("base", "all")
        ),
        key=lambda v: (order.index(v["frame"]), pairs.index(v["pair"])),
    )
    return rows
