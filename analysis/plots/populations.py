import matplotlib.pyplot as plt

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d8d7d2"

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
    }
)


def draw(out, a):
    d, c, n = a["differences"], a["composition"], a["net_effects"]
    same = c["same_accounts_allfive_both"]
    mass = c["vote_mass_all_5000"]
    assert n["enriched_own"]["flagged"] == 435 and n["profile_own"]["flagged"] == 1192
    assert (
        n["enriched_allfive"]["flagged"] == 327
        and n["profile_allfive"]["flagged"] == 836
    )
    assert n["enriched_shared"]["flagged"] == 420 and same["n"] == 314

    rows = [
        (
            "Own flagged accounts (435 and 1,192)",
            d["own_enriched_minus_profile"]["point"],
            d["own_enriched_minus_profile"]["CI95"],
            0,
        ),
        (
            "Own flags by all five votes (327 and 836)",
            d["allfive_enriched_minus_profile"]["point"],
            d["allfive_enriched_minus_profile"]["CI95"],
            0,
        ),
        (
            "Non-Benign votes over all 5,000 accounts",
            mass["difference"],
            mass["difference_CI95"],
            0,
        ),
        (
            "Accounts both protocols flag (420)",
            d["shared_enriched_minus_profile"]["point"],
            d["shared_enriched_minus_profile"]["CI95"],
            1,
        ),
        (
            "Both flag by all five votes (314)",
            same["difference"],
            same["difference_CI95"],
            1,
        ),
    ]
    style = {0: (BLUE, "o"), 1: (ORANGE, "s")}
    ys = [5.0, 4.0, 3.0, 1.2, 0.2]

    fig, ax = plt.subplots(figsize=(5.94, 2.35))
    ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
    for (label, point, ci, grp), y in zip(rows, ys):
        colour, marker = style[grp]
        p, lo, hi = 100 * point, 100 * ci[0], 100 * ci[1]
        ax.plot(
            [lo, hi],
            [y, y],
            color=colour,
            linewidth=1.6,
            solid_capstyle="round",
            zorder=3,
        )
        ax.scatter(
            [p],
            [y],
            s=30,
            color=colour,
            marker=marker,
            edgecolor="white",
            linewidth=0.9,
            zorder=4,
        )
        ax.text(-69, y, label, ha="left", va="center", fontsize=7.2, color=INK)
        ax.text(
            41.5,
            y,
            f"{p:+.1f}  [{lo:+.1f}, {hi:+.1f}]".replace("-", "−"),
            ha="right",
            va="center",
            fontsize=7.2,
            color=INK,
        )
    ax.text(
        -69,
        5.85,
        "Populations not defined by both protocols' flags",
        ha="left",
        va="center",
        fontsize=7.2,
        color=MUTED,
        style="italic",
    )
    ax.text(
        -69,
        2.05,
        "Populations defined by both protocols' flags",
        ha="left",
        va="center",
        fontsize=7.2,
        color=MUTED,
        style="italic",
    )
    ax.text(
        -0.8,
        -0.72,
        "enriched releases less",
        ha="right",
        va="center",
        fontsize=6.6,
        color=MUTED,
    )
    ax.text(
        0.8,
        -0.72,
        "enriched releases more",
        ha="left",
        va="center",
        fontsize=6.6,
        color=MUTED,
    )

    ax.set_xlim(-70, 42)
    ax.set_ylim(-1.05, 6.3)
    ax.set_xticks([-20, -10, 0, 10, 20])
    ax.set_xticklabels(["−20", "−10", "0", "+10", "+20"])
    ax.set_yticks([])
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_bounds(-20, 20)
    ax.set_xlabel(
        "Net edit effect, enriched minus profile-only (percentage points, 95% interval)",
        x=(0 + 70) / 112,
    )
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "net_effect_populations.pdf", bbox_inches="tight")
    plt.close(fig)
