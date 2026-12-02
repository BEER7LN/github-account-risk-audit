import csv


def table8(frame, effects, glm):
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
    write("table_8.csv", result["table_8"])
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
    write("table_S22.csv", temperatures)
    write(
        "table_S23.csv",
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
        "table_S10.csv",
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
