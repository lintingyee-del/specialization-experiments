"""Plot one full 1.5B run after running report.py. Needs Matplotlib and a CJK font."""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt


INK, MUTED, GRID = "#162E44", "#465F73", "#DBE4EA"
BLUE, TEAL, RUST = "#275CB4", "#00776D", "#B4471D"


def panel(title, height, bounds):
    fig = plt.figure(figsize=(10, height), facecolor="white")
    fig.text(.04, 1 - .39 / height, title, fontsize=17, weight="bold")
    fig.text(.96, 1 - .38 / height, "Qwen2.5-1.5B-Instruct  ·  Spider 留出集",
             ha="right", color=MUTED, fontsize=10)
    ax = fig.add_axes(bounds)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=MUTED)
    ax.set_axisbelow(True)
    return fig, ax


def interval(row):
    return f"[{row.ci95_lo:+.2f}, {row.ci95_hi:+.2f}]".replace("-", "−")


def save(fig, path):
    fig.savefig(path, dpi=200)
    plt.close(fig)


def accuracy(mean, folder):
    fig, ax = panel("专用训练前后的 SQL 执行准确率", 4.6, [.17, .19, .51, .61])
    ax.set(xlim=(41.5, 56), ylim=(-.45, 3.55), xticks=[42, 45, 48, 51, 54],
           xlabel="执行准确率 EX（%）", yticks=[])
    ax.grid(axis="x", color=GRID)
    for y, (arm, name) in enumerate([("U", "随机题 U"), ("H", "困难题 H"),
                                     ("E", "容易题 E"), ("0", "无公共训练")]):
        m, q, d = (mean.loc[f"{key}_{arm}"] for key in "MQD")
        ax.text(-.255, y, name, transform=ax.get_yaxis_transform(), va="center")
        ax.plot([m.estimate, q.estimate], [y, y], color="#A7BAC8", lw=2.5)
        for row, color, marker, label in [(m, BLUE, "o", "训练前 M"), (q, TEAL, "s", "训练后 Q")]:
            ax.plot(row.estimate, y, marker, color=color, ms=9, label=label if y == 0 else None)
            ax.text(row.estimate, y + .18, f"{row.estimate:.2f}", ha="center",
                    color=color, weight="bold")
        ax.text(1.17, y, f"{d.estimate:+.2f}", transform=ax.get_yaxis_transform(),
                ha="right", va="center", weight="bold")
        ax.text(1.22, y, interval(d), transform=ax.get_yaxis_transform(), va="center", color=MUTED)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, borderaxespad=0,
              handletextpad=.15, columnspacing=1.5, frameon=False)
    fig.text(.72, .837, "增益 D 及 95% 区间（百分点）", color=MUTED, fontsize=10)
    save(fig, folder / "accuracy.png")


def contrasts(metrics, folder):
    fig, ax = panel("专用增益的变化与种子差异", 5.85, [.25, .14, .46, .72])
    ax.set(xlim=(-6, 8), xticks=range(-6, 9, 2), xlabel="专用增益之差（百分点）",
           ylim=(-.55, 6.9), yticks=[])
    ax.grid(axis="x", color=GRID)
    ax.axvline(0, color=MUTED, lw=1.2)
    fig.text(.755, .89, "估计值       95% 配对区间", color=MUTED, fontsize=10)
    transform = ax.get_yaxis_transform()
    diff = metrics.loc["delta_D_H_minus_E"]
    rows = [(6.3 - i, label, metrics.loc[("delta_D_" + arm, "mean")], TEAL)
            for i, (arm, label) in enumerate([("E", "容易题 − 无公共训练"),
                                               ("H", "困难题 − 无公共训练"),
                                               ("U", "随机题 − 无公共训练")])]
    rows.append((3, "困难题 − 容易题（均值）", diff.loc["mean"], RUST))
    for i, (seed, row) in enumerate(diff.drop("mean").iterrows()):
        rows.append((2 - i, f"种子 {seed}", row, BLUE))
    for y, label, row, color in rows:
        weight = "bold" if color == RUST else "normal"
        ax.text(-.46 if color != BLUE else -.32, y, label, transform=transform,
                va="center", color=RUST if color == RUST else INK, weight=weight)
        ax.hlines(y, row.ci95_lo, row.ci95_hi, color=color, lw=2)
        ax.plot(row.estimate, y, "D" if color == RUST else "o", color=color, ms=8)
        amount = f"{row.estimate:+.2f}".replace("-", "−")
        ax.text(1.17, y, amount, transform=transform, ha="right", va="center",
                color=color, weight="bold")
        ax.text(1.22, y, interval(row), transform=transform, va="center", color=MUTED)
    ax.plot([-.46, 1.54], [3.65, 3.65], transform=transform, clip_on=False, color=GRID, lw=1)
    save(fig, folder / "contrasts.png")


def difficulty(table, folder):
    labels = ["[0,.2)", "[.2,.4)", "[.4,.6)", "[.6,.8)", "[.8,1]"]
    gain = table[(table.metric == "D_0") & (table.seed == "mean")].set_index("bin").loc[labels]
    fig, ax = panel("不同初始成功率下的专用增益", 5.1, [.11, .23, .85, .60])
    ax.set(ylim=(-18, 38), yticks=range(-10, 31, 10), ylabel="专用增益 D₀（百分点）")
    ax.grid(axis="y", color=GRID)
    ax.axhline(0, color=MUTED, lw=1.2)
    for x, (_, row) in enumerate(gain.iterrows()):
        positive = row.estimate >= 0
        color = TEAL if positive else RUST
        ax.bar(x, row.estimate, width=.54, color=color, alpha=.23)
        ax.vlines(x, row.ci95_lo, row.ci95_hi, color=color, lw=2)
        ax.plot(x, row.estimate, "o", color=color, ms=8)
        y = row.ci95_hi + 1.5 if positive else row.ci95_lo - 1.5
        ax.text(x, y, f"{row.estimate:+.2f}".replace("-", "−"),
                ha="center", va="bottom" if positive else "top", weight="bold", color=color)
    bins = ["[0%, 20%)", "[20%, 40%)", "[40%, 60%)", "[60%, 80%)", "[80%, 100%]"]
    ax.set_xticks(range(5), [f"{b}\n{n} 题" for b, n in zip(bins, gain.questions)])
    ax.set_xlabel("原始模型独立采样的成功率（从难到易）", labelpad=9)
    fig.text(.96, .855, "竖线为 95% 配对区间", ha="right", color=MUTED, fontsize=10)
    save(fig, folder / "difficulty.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="full run with report.py outputs")
    folder = parser.parse_args().folder
    fonts = ["Noto Sans CJK SC", "Noto Sans CJK JP", "PingFang SC", "Microsoft YaHei", "SimHei"]
    font = next((f for f in fonts if f in font_manager.get_font_names()), None)
    if font is None:
        parser.error("Install a Chinese font such as Noto Sans CJK.")
    plt.rcParams.update({"font.family": ["DejaVu Sans", font], "font.size": 11,
                         "text.color": INK, "axes.labelcolor": MUTED})
    metrics = pd.read_csv(folder / "metrics.csv").set_index(["metric", "seed"])
    accuracy(metrics.xs("mean", level="seed"), folder)
    contrasts(metrics, folder)
    difficulty(pd.read_csv(folder / "by_difficulty.csv"), folder)
