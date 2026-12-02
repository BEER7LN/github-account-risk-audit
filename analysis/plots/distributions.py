import matplotlib.pyplot as plt
import numpy as np


def draw(out, distributions):
    plt.rcParams.update(
        {
            "font.size": 9,
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )

    labels = ["Benign", "Likely Malicious", "Malicious"]
    colors = ["#4083a8", "#e5a54f", "#b6555a"]
    groups = [
        (
            name,
            {
                label: distributions[c]["classes"].get(code, 0)
                for code, label in zip("BLM", labels)
            },
            distributions[c]["n"],
        )
        for name, c in (
            ("Profile-only\noriginal", "W"),
            ("Profile-only\n+ source count", "A1"),
            ("Profile-only\nedited", "C2"),
            ("Enriched\noriginal", "P"),
            ("Enriched\nedited", "C4"),
        )
    ]
    fig, ax = plt.subplots(figsize=(7.1, 3.4))
    bottom = np.zeros(len(groups))
    for label, color in zip(labels, colors):
        values = np.array([100 * group[1].get(label, 0) / group[2] for group in groups])
        ax.bar(
            np.arange(len(groups)),
            values,
            bottom=bottom,
            color=color,
            label=label,
            width=0.67,
        )
        if label == "Benign":
            for index, value in enumerate(values):
                ax.text(
                    index,
                    value / 2,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold",
                )
        bottom += values
    ax.set_xticks(range(len(groups)), [group[0] for group in groups])
    ax.set_ylabel("Share of account labels (%)")
    ax.set_ylim(0, 106)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, frameon=False)
    for index, group in enumerate(groups):
        ax.text(index, 102, f"n={group[2]:,}", ha="center", fontsize=8)
    fig.savefig(out / "label_distributions.pdf", dpi=220)
    plt.close(fig)
