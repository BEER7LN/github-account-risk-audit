import matplotlib.pyplot as plt

ORANGE = "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d8d7d2"
MINUS = "−"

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

LABELS = {
    ("minimal", "minimal"): "own minimal, shown minimal",
    ("minimal", "active"): "own minimal, shown active",
    ("active", "minimal"): "own active, shown minimal",
    ("active", "active"): "own active, shown active",
}


def fmt(x):
    return f"{x:+.1f}".replace("-", MINUS)


def pct(entry):
    point = entry["point"] if "point" in entry else entry["estimate"]
    return 100 * point, 100 * entry["CI95"][0], 100 * entry["CI95"][1]


def regimes(result):
    net, placebo = result["paired_effects"]["net"], result["paired_effects"]["placebo"]
    glm = result["glm53"]
    g = glm["differences"]
    return [
        (
            "Account's own statistics, raw",
            pct(placebo["real_minus_profile_raw"]),
            pct(g["raw_enriched_minus_profile"]),
            False,
        ),
        (
            "Another account's statistics, raw",
            pct(placebo["placebo_minus_profile_raw"]),
            pct(g["raw_placebo_minus_profile"]),
            False,
        ),
        (
            "Account's own statistics, net of a repeat",
            pct(net["own_enriched_minus_profile"]),
            pct(g["net_enriched_minus_profile"]),
            True,
        ),
        (
            "Edit also simulates activity, net of a repeat",
            pct(glm["deepseek_five_vote_full_bundle"]["net_minus_profile"]),
            pct(g["net_full_bundle_minus_profile"]),
            True,
        ),
    ]


def draw(out, result):
    cells = {(v["own"], v["received"], v["model"]): v for v in result["table_S15"]}
    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(6.46, 4.5),
        gridspec_kw={"height_ratios": [1.5, 1.1], "hspace": 0.5},
    )

    y = 9.6
    ticks, ticklabels = [], []
    for model in ("DeepSeek", "GLM-5.3"):
        top.text(
            -0.02,
            y + 0.15,
            model,
            transform=top.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7.3,
            style="italic",
            color=INK,
        )
        y -= 1.0
        for key in LABELS:
            c = cells[key + (model,)]
            real, shown = c["real_pct"], c["placebo_pct"]
            top.plot([real, shown], [y, y], color=ORANGE, linewidth=1.2, zorder=2)
            top.scatter([real], [y], s=26, color=ORANGE, zorder=3)
            top.scatter(
                [shown],
                [y],
                s=26,
                facecolor="white",
                edgecolor=ORANGE,
                linewidth=1.1,
                zorder=4,
            )
            top.text(
                74,
                y,
                f"{fmt(c['difference_pp'])}  [{fmt(c['low95'])}, {fmt(c['high95'])}]",
                ha="left",
                va="center",
                fontsize=6.6,
                color=INK,
            )
            ticks.append(y)
            ticklabels.append(f"{LABELS[key]} (n = {c['n']:,})")
            y -= 1.0
        y -= 0.4
    top.set_yticks(ticks, ticklabels, fontsize=6.8)
    top.tick_params(axis="y", length=0)
    top.set_xlim(0, 101)
    top.set_xticks(range(0, 71, 10))
    top.spines["bottom"].set_bounds(0, 70)
    top.set_ylim(y + 0.5, 10.2)
    top.set_xlabel("Raw release under the matched edit (%)", x=35 / 101)
    top.xaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    top.set_axisbelow(True)
    for side in ("top", "right", "left"):
        top.spines[side].set_visible(False)
    top.set_title(
        "(a) Release with the account's own statistics and with another account's",
        loc="left",
        fontsize=7.4,
        pad=14,
    )
    top.legend(
        [
            plt.Line2D([], [], marker="o", color=ORANGE, linestyle="", markersize=4.6),
            plt.Line2D(
                [],
                [],
                marker="o",
                markerfacecolor="white",
                markeredgecolor=ORANGE,
                linestyle="",
                markersize=4.6,
            ),
        ],
        ["own statistics", "another account's statistics"],
        loc="lower left",
        bbox_to_anchor=(0.0, 0.99),
        ncol=2,
        frameon=False,
        fontsize=6.6,
        handletextpad=0.3,
    )
    top.text(
        74,
        10.25,
        "another minus own [95% CI]",
        ha="left",
        va="bottom",
        fontsize=6.4,
        color=MUTED,
    )

    for yy, (label, ds, glm, net) in zip((3.9, 2.6, 1.3, 0.0), regimes(result)):
        for off, (p, lo, hi), marker, colour in (
            (0.22, ds, "o", INK),
            (-0.22, glm, "D", MUTED),
        ):
            bottom.plot(
                [lo, hi],
                [yy + off] * 2,
                color=colour,
                linewidth=1.3,
                solid_capstyle="round",
                zorder=3,
            )
            bottom.scatter(
                [p],
                [yy + off],
                s=22,
                marker=marker,
                zorder=4,
                facecolor=colour if net else "white",
                edgecolor=colour,
                linewidth=1.0,
            )
            bottom.text(
                41,
                yy + off,
                f"{fmt(p)}  [{fmt(lo)}, {fmt(hi)}]",
                ha="right",
                va="center",
                fontsize=6.5,
                color=colour,
            )
        bottom.text(-62, yy, label, ha="left", va="center", fontsize=6.9, color=INK)
    bottom.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
    bottom.set_yticks([])
    bottom.set_xlim(-62, 41)
    bottom.set_xticks([-20, -10, 0, 10, 20])
    bottom.set_xticklabels([f"{MINUS}20", f"{MINUS}10", "0", "+10", "+20"])
    bottom.set_ylim(-0.6, 4.5)
    bottom.xaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    bottom.set_axisbelow(True)
    for side in ("top", "right", "left"):
        bottom.spines[side].set_visible(False)
    bottom.spines["bottom"].set_bounds(-20, 20)
    bottom.set_xlabel(
        "Enriched arm minus profile-only edit (percentage points, 95% interval)",
        x=62 / 103,
    )
    bottom.set_title(
        "(b) The reduction under each kind of statistic",
        loc="left",
        fontsize=7.4,
        pad=6,
    )
    bottom.legend(
        [
            plt.Line2D(
                [],
                [],
                marker="o",
                color=INK,
                linestyle="-",
                linewidth=1.1,
                markersize=4,
            ),
            plt.Line2D(
                [],
                [],
                marker="D",
                color=MUTED,
                linestyle="-",
                linewidth=1.1,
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
    fig.savefig(out / "placebo_activity.pdf", bbox_inches="tight")
    plt.close(fig)
