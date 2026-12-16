import matplotlib.pyplot as plt

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d8d7d2"
SHARED = "#7d7a74"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Charis SIL", "Latin Modern Roman", "DejaVu Serif"],
        "font.size": 7.2,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Charis SIL",
        "mathtext.it": "Charis SIL:italic",
        "mathtext.bf": "Charis SIL:bold",
    }
)


def pct(entry):
    point = entry["point"] if "point" in entry else entry["estimate"]
    return 100 * point, 100 * entry["CI95"][0], 100 * entry["CI95"][1]


def differences(result):
    net, glm = result["paired_effects"]["net"], result["glm53"]
    removed = next(v for v in result["table_S4"] if v["measure"] == "flags_archived")
    return [
        (
            "Each protocol's own flags, net of a repeat",
            pct(net["own_enriched_minus_profile"]),
            pct(glm["differences"]["net_enriched_minus_profile"]),
        ),
        (
            "Flags removed over all 5,000 accounts",
            (removed["difference_pp"], removed["low95"], removed["high95"]),
            pct(glm["flags_removed_all_accounts"]["enriched_minus_profile"]),
        ),
        (
            "Accounts both protocols flag, net of a repeat",
            pct(net["shared_enriched_minus_profile"]),
            pct(glm["shared_flagged"]["net_difference"]),
        ),
    ]


def draw(out, result):
    comp = result["flag_overlap"]
    diffs = differences(result)
    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(6.46, 3.55),
        gridspec_kw={"height_ratios": [1.0, 1.45], "hspace": 0.62},
    )

    models = ["DeepSeek", "GLM-5.3"]
    segments = ("profile_only", "both", "enriched_only")
    colours = dict(zip(segments, (BLUE, SHARED, ORANGE)))
    for y, model in zip((1.0, 0.0), models):
        edge = 0
        for seg in segments:
            n = comp[model][seg]["n"]
            top.barh(
                y,
                n,
                left=edge,
                height=0.5,
                color=colours[seg],
                zorder=3,
                edgecolor="white",
                linewidth=0.6,
            )
            if n > 250:
                top.text(
                    edge + n / 2,
                    y,
                    f"{n:,}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=7.0,
                    zorder=4,
                )
            edge += n
        small = comp[model]["enriched_only"]["n"]
        note = edge + 60
        if small <= 250:
            top.text(
                note, y, f"{small:,}", ha="left", va="center", color=MUTED, fontsize=6.8
            )
            note += 260
        top.text(
            note + 60,
            y,
            "returned to Benign by a repeat: "
            f"{comp[model]['profile_only']['repeat_Benign_pct']:.1f}% of blue, "
            f"{comp[model]['both']['repeat_Benign_pct']:.1f}% of grey",
            ha="left",
            va="center",
            color=MUTED,
            fontsize=6.5,
        )
    top.set_yticks([1.0, 0.0], models)
    top.set_xlim(0, 7600)
    top.set_xticks([0, 1000, 2000, 3000], ["0", "1,000", "2,000", "3,000"])
    top.spines["bottom"].set_bounds(0, 3500)
    top.set_ylim(-0.5, 1.5)
    top.set_xlabel("Flagged accounts of the 5,000", x=3500 / 7600 / 2)
    top.set_title(
        "(a) Which accounts each protocol flags", loc="left", fontsize=7.4, pad=17
    )
    top.legend(
        [plt.Rectangle((0, 0), 1, 1, color=colours[s]) for s in segments],
        [
            "Flagged by the profile-only protocol only",
            "By both",
            "By the enriched protocol only",
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 0.98),
        ncol=3,
        frameon=False,
        fontsize=6.6,
        handlelength=1.0,
        handleheight=0.8,
        columnspacing=1.2,
    )
    for side in ("top", "right", "left"):
        top.spines[side].set_visible(False)
    top.tick_params(axis="y", length=0)
    top.xaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    top.set_axisbelow(True)

    for y, (label, ds, glm) in zip((2.0, 1.0, 0.0), diffs):
        for offset, (p, lo, hi), marker, colour in (
            (0.17, ds, "o", INK),
            (-0.17, glm, "D", MUTED),
        ):
            bottom.plot(
                [lo, hi],
                [y + offset] * 2,
                color=colour,
                linewidth=1.4,
                solid_capstyle="round",
                zorder=3,
            )
            bottom.scatter(
                [p],
                [y + offset],
                s=22,
                marker=marker,
                color=colour,
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
            )
            bottom.text(
                41,
                y + offset,
                f"{p:+.1f}  [{lo:+.1f}, {hi:+.1f}]".replace("-", "−"),
                ha="right",
                va="center",
                fontsize=6.6,
                color=colour,
            )
        bottom.text(-62, y, label, ha="left", va="center", fontsize=7.0, color=INK)
    bottom.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
    bottom.text(
        -0.8,
        -0.62,
        "enriched releases less",
        ha="right",
        va="center",
        fontsize=6.4,
        color=MUTED,
    )
    bottom.text(
        0.8,
        -0.62,
        "enriched releases more",
        ha="left",
        va="center",
        fontsize=6.4,
        color=MUTED,
    )
    bottom.set_yticks([])
    bottom.set_xlim(-62, 41)
    bottom.set_xticks([-20, -10, 0, 10, 20])
    bottom.set_xticklabels(["−20", "−10", "0", "+10", "+20"])
    bottom.set_ylim(-0.85, 2.5)
    bottom.xaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    bottom.set_axisbelow(True)
    for side in ("top", "right", "left"):
        bottom.spines[side].set_visible(False)
    bottom.spines["bottom"].set_bounds(-20, 20)
    bottom.set_xlabel(
        "Enriched minus profile-only release (percentage points, 95% interval)",
        x=62 / 103,
    )
    bottom.set_title(
        "(b) The difference on three populations", loc="left", fontsize=7.4, pad=6
    )
    bottom.legend(
        [
            plt.Line2D(
                [],
                [],
                marker="o",
                color=INK,
                linestyle="-",
                linewidth=1.2,
                markersize=4,
            ),
            plt.Line2D(
                [],
                [],
                marker="D",
                color=MUTED,
                linestyle="-",
                linewidth=1.2,
                markersize=3.6,
            ),
        ],
        ["DeepSeek", "GLM-5.3"],
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        ncol=2,
        frameon=False,
        fontsize=6.6,
        handletextpad=0.4,
        borderaxespad=0.1,
    )
    fig.savefig(out / "flagged_composition.pdf", bbox_inches="tight")
    plt.close(fig)
