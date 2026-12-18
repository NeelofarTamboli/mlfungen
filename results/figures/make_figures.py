"""Publication figures for the final report.

Every value plotted here is read from a committed result file or recomputed from
committed per-site predictions -- nothing is simulated, smoothed or interpolated.
Sources, per figure:

    fig1  results/person_b_acceptors_all.tsv          (replicate usage, read support)
    fig2  results/model_comparison.tsv + results/cnn_*_v2.json
    fig3  results/cnn_*_v2.json                       (visible_context runs)
    fig4  results/model_comparison.tsv,
          results/pretrained_metrics_test_chr1_chr3.tsv,
          results/pretrained_metrics_pangolin_test_chr1_chr3.tsv,
          results/pangolin_finetuned_brain_fold*_mean_predictions.tsv.gz
    fig5  results/pangolin_finetuned_brain_fold*_mean.json + their predictions

The fine-tuned Pangolin files live on branch `results/pangolin-finetune-brain-fold1`.
Fetch them into the working tree before running:

    git checkout origin/results/pangolin-finetune-brain-fold1 -- \
        results/pangolin_finetuned_brain_fold1_mean.json \
        results/pangolin_finetuned_brain_fold1_mean_predictions.tsv.gz ...

Run from the repository root:  python results/figures/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.evaluate import regression_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = RESULTS / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Validated categorical slots (dataviz reference palette, light surface, fixed order).
# scripts/validate_palette.js: no FAIL; contrast WARN -> every mark carries a visible
# direct label, which is the documented relief.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
)
INK, INK2, GRID = "#191919", "#666666", "#d8d8d8"

TEST_CHROMS = ["chr1", "chr3", "chr5", "chr7", "chr9"]
PRETRAINED_CHROMS = ["chr1", "chr3"]

plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.8,
    "text.color": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "lines.linewidth": 2.0,
})


def tidy(ax, *, grid_axis="y"):
    """Recessive grid and axes: no top/right spine, grid behind the marks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.8)


def labels() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "person_b_acceptors_all.tsv", sep="\t")


def cnn(name: str) -> dict:
    return json.loads((RESULTS / f"cnn_{name}_v2.json").read_text())


def comparison() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "model_comparison.tsv", sep="\t")


def finetune_predictions() -> dict[str, pd.DataFrame]:
    """Per-fold test predictions plus their mean, keyed by label."""
    out: dict[str, pd.DataFrame] = {}
    frames = {}
    for fold in (1, 2, 3):
        path = RESULTS / f"pangolin_finetuned_brain_fold{fold}_mean_predictions.tsv.gz"
        if not path.exists():
            raise SystemExit(f"missing {path.name} -- see this file's docstring")
        frame = pd.read_csv(path, sep="\t")
        frame = frame[frame["split"] == "test"]
        frames[fold] = frame.set_index("site_id")
        out[f"init {fold}"] = frame
    shared = frames[1].index
    for fold in (2, 3):
        shared = shared.intersection(frames[fold].index)
    mean = frames[1].loc[shared, ["chrom", "target"]].copy()
    mean["prediction"] = sum(frames[f].loc[shared, "prediction"] for f in (1, 2, 3)) / 3
    out["mean of 3"] = mean.reset_index()
    return out


def subset_metrics(frame: pd.DataFrame, chroms: list[str] | None, alternative: bool) -> dict:
    if chroms is not None:
        frame = frame[frame["chrom"].isin(chroms)]
    if alternative:
        frame = frame[frame["target"].between(0.1, 0.9, inclusive="both")]
    return regression_metrics(frame["target"], frame["prediction"])


# --------------------------------------------------------------------------- fig 1
def figure_replicate_reliability() -> None:
    """Replicate agreement and how label reliability varies with read support."""
    data = labels()
    test = data[data["chrom"].isin(TEST_CHROMS)].copy()
    overall = regression_metrics(test["usage_rep1"], test["usage_rep2"])

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))

    # (a) replicate scatter as a density hexbin: sequential single hue, light -> dark.
    ax = axes[0]
    hexes = ax.hexbin(
        test["usage_rep1"], test["usage_rep2"], gridsize=45, bins="log",
        cmap="Blues", mincnt=1, linewidths=0,
    )
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=3)
    ax.set_xlabel("Replicate 1 usage")
    ax.set_ylabel("Replicate 2 usage")
    ax.set_title("a  Replicate agreement, held-out test sites", loc="left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(
        0.04, 0.95,
        f"n = {overall['n_sites']:,}\nPearson {overall['pearson']:.3f}\n"
        f"Spearman {overall['spearman']:.3f}",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.5, color=INK,
    )
    bar = fig.colorbar(hexes, ax=ax, pad=0.02, fraction=0.046)
    bar.set_label("sites per bin", fontsize=7, color=INK2)
    bar.ax.tick_params(labelsize=6.5, length=2, color=GRID)
    bar.outline.set_edgecolor(GRID)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(length=3, width=0.8)

    # (b) agreement and the Spearman-Brown ceiling by minimum read support.
    test["support"] = test[["read_support_rep1", "read_support_rep2"]].min(axis=1)
    edges = [(0, 1), (1, 5), (5, 20), (20, 100), (100, np.inf)]
    names, counts, correlations, ceilings = [], [], [], []
    for low, high in edges:
        group = test[(test["support"] >= low) & (test["support"] < high)]
        metrics = regression_metrics(group["usage_rep1"], group["usage_rep2"])
        names.append(f"{low:g}–{high:g}" if np.isfinite(high) else f"≥{low:g}")
        counts.append(metrics["n_sites"])
        correlations.append(metrics["pearson"])
        ceilings.append(np.sqrt(2 * metrics["pearson"] / (1 + metrics["pearson"])))

    ax = axes[1]
    positions = np.arange(len(names))
    ax.plot(positions, ceilings, marker="s", markersize=6, color=ORANGE,
            label="Pearson ceiling on the replicate mean")
    ax.plot(positions, correlations, marker="o", markersize=6, color=BLUE,
            label="r(replicate 1, replicate 2)")
    for x, (corr, ceil) in enumerate(zip(correlations, ceilings)):
        ax.annotate(f"{corr:.3f}", (x, corr), textcoords="offset points", xytext=(0, -13),
                    ha="center", fontsize=6.8, color=INK)
        ax.annotate(f"{ceil:.3f}", (x, ceil), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=6.8, color=INK)
    ax.xaxis.set_major_locator(FixedLocator(positions))
    ax.set_xticklabels(names)
    ax.set_ylim(0.70, 1.02)
    ax.set_xlabel("Minimum read support across replicates")
    ax.set_ylabel("Pearson")
    ax.set_title("b  Label reliability by read support", loc="left")
    ax.legend(loc="lower right")
    tidy(ax)

    # (c) how many sites sit in each support bin.
    ax = axes[2]
    ax.bar(positions, counts, color=BLUE, width=0.62)
    for x, count in zip(positions, counts):
        ax.annotate(f"{count:,}", (x, count), textcoords="offset points", xytext=(0, 3),
                    ha="center", fontsize=6.8, color=INK)
    ax.xaxis.set_major_locator(FixedLocator(positions))
    ax.set_xticklabels(names)
    ax.set_ylim(0, max(counts) * 1.16)
    ax.set_xlabel("Minimum read support across replicates")
    ax.set_ylabel("Test sites")
    ax.set_title("c  Test sites per support bin", loc="left")
    tidy(ax)

    fig.tight_layout()
    fig.savefig(OUT / "fig1_replicate_reliability.png")
    plt.close(fig)


# --------------------------------------------------------------------------- fig 2
def figure_context_length() -> None:
    """Test Pearson against sequence-context length, by architecture."""
    table = comparison()
    table = table[table["test_set"] == "test_all"]

    families = {
        "deep": (BLUE, [(80, "cnn_80bp_deep"), (400, "cnn_400bp_deep"),
                        (2000, "cnn_2000bp_deep"), (10000, "cnn_10000bp_deep")]),
        "dilated": (ORANGE, [(80, "cnn_80bp_dilated"), (400, "cnn_400bp_dilated"),
                             (2000, None), (10000, None)]),
        "local_global": (AQUA, [(400, "cnn_400bp_local_global"),
                                (2000, "cnn_2000bp_local_global"),
                                (10000, "cnn_10000bp_local_global")]),
    }
    # The 2 kb and 10 kb dilated runs are absent from model_comparison.tsv; read them
    # from their own result files so the dilated line is complete.
    from_json = {
        ("dilated", 2000): cnn("2000bp_mean_dilated"),
        ("dilated", 10000): cnn("10000bp_mean_dilated"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharex=True)
    for subset, ax, title in (
        ("all", axes[0], "a  All test sites (n = 42,738)"),
        ("alternative_0.1_to_0.9", axes[1], "b  Alternative sites, usage 0.1–0.9 (n = 20,693)"),
    ):
        for family, (color, points) in families.items():
            xs, ys = [], []
            for context, model in points:
                if model is None:
                    block = from_json[(family, context)]["test"][subset]
                    value = block["pearson"]
                else:
                    row = table[(table["model"] == model) & (table["subset"] == subset)]
                    if row.empty:
                        continue
                    value = float(row.iloc[0]["pearson"])
                xs.append(context)
                ys.append(value)
            # 2 px surface ring so near-coincident markers stay separable.
            ax.plot(xs, ys, marker="o", markersize=7, color=color, label=family,
                    markeredgecolor="white", markeredgewidth=1.5)
            # Selective labels: only the headline `deep` line is annotated; the other
            # two are identified by the legend and read against the axis. Every value
            # appears in Table A of the report.
            if family == "deep":
                for x, y in zip(xs, ys):
                    ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 9),
                                ha="center", fontsize=7, color=INK)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([80, 400, 2000, 10000]))
        ax.set_xticklabels(["80 bp", "400 bp", "2 kb", "10 kb"])
        ax.minorticks_off()
        ax.set_xlabel("Sequence context (input window)")
        ax.set_title(title, loc="left")
        tidy(ax)
    axes[0].set_ylabel("Test Pearson")
    axes[0].set_ylim(0.30, 0.48)
    axes[1].set_ylim(0.18, 0.33)
    axes[0].legend(loc="lower right", title="architecture", title_fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_context_length.png")
    plt.close(fig)


# --------------------------------------------------------------------------- fig 3
def figure_full_vs_masked() -> None:
    """Models retrained with masked flanks against their unmasked controls."""
    groups = [
        ("deep, 10 kb input", [
            ("full 10 kb", cnn("10000bp_mean_deep")),
            ("visible 2 kb", cnn("10000bp_mean_deep_visible2000bp")),
            ("visible 400 bp", cnn("10000bp_mean_deep_visible400bp")),
        ]),
        ("dilated, 10 kb input", [
            ("full 10 kb", cnn("10000bp_mean_dilated")),
            ("visible 2 kb", cnn("10000bp_mean_dilated_visible2000bp")),
        ]),
        ("dilated, 400 bp input", [
            ("full 400 bp", cnn("400bp_mean_dilated")),
            ("visible 80 bp", cnn("400bp_mean_dilated_visible80bp")),
        ]),
    ]
    shades = {"full": BLUE, "masked": ORANGE}

    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    position, ticks, tick_labels, boundaries = 0.0, [], [], []
    for group_name, entries in groups:
        start = position
        for label, result in entries:
            value = result["test"]["all"]["pearson"]
            colour = shades["full"] if label.startswith("full") else shades["masked"]
            ax.bar(position, value, width=0.62, color=colour)
            ax.annotate(f"{value:.3f}", (position, value), textcoords="offset points",
                        xytext=(0, 3), ha="center", fontsize=7, color=INK)
            ticks.append(position)
            tick_labels.append(label)
            position += 1
        ax.annotate(group_name, ((start + position - 1) / 2, -0.155), xycoords=("data", "axes fraction"),
                    ha="center", fontsize=8, color=INK)
        boundaries.append(position - 0.5)
        position += 0.7
    for edge in boundaries[:-1]:
        ax.axvline(edge + 0.35, color=GRID, linewidth=0.8)

    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels(tick_labels, fontsize=7)
    ax.tick_params(axis="x", pad=2)
    ax.set_ylim(0, 0.52)
    ax.set_ylabel("Test Pearson, all sites")
    ax.set_title(
        "Context masking: each bar is a separate model retrained with its flanks hidden",
        loc="left",
    )
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=BLUE, label="unmasked control"),
        plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="retrained with masked flanks"),
    ]
    ax.legend(handles=handles, loc="upper right")
    tidy(ax)
    fig.subplots_adjust(bottom=0.26, top=0.90)
    fig.savefig(OUT / "fig3_full_vs_masked.png")
    plt.close(fig)


# --------------------------------------------------------------------------- fig 4
def figure_model_families() -> None:
    """Every model family on the one test set they share: chr1 + chr3."""
    table = comparison()
    table = table[table["test_set"] == "test_chr1_chr3"]
    spliceai = pd.read_csv(RESULTS / "pretrained_metrics_test_chr1_chr3.tsv", sep="\t")
    pangolin = pd.read_csv(RESULTS / "pretrained_metrics_pangolin_test_chr1_chr3.tsv", sep="\t")
    finetuned = finetune_predictions()["mean of 3"]

    def from_comparison(model: str, subset: str) -> float:
        row = table[(table["model"] == model) & (table["subset"] == subset)]
        return float(row.iloc[0]["pearson"])

    def from_pretrained(frame: pd.DataFrame, model: str, subset: str) -> float:
        row = frame[(frame["model"] == model) & (frame["subset"] == subset)]
        return float(row.iloc[0]["pearson"])

    rows = [
        ("Ridge\nlocal features", from_comparison("ridge", "all"),
         from_comparison("ridge", "alternative_0.1_to_0.9"), "trained on our labels"),
        ("Gradient boosting\nlocal features", from_comparison("gradient_boosting", "all"),
         from_comparison("gradient_boosting", "alternative_0.1_to_0.9"), "trained on our labels"),
        ("CNN 2 kb deep\nbest from scratch", from_comparison("cnn_2000bp_deep", "all"),
         from_comparison("cnn_2000bp_deep", "alternative_0.1_to_0.9"), "trained on our labels"),
        ("SpliceAI\nzero-shot", from_pretrained(spliceai, "SpliceAI", "all"),
         from_pretrained(spliceai, "SpliceAI", "alternative_0.1_to_0.9"), "pretrained, no fitting"),
        ("Pangolin\nzero-shot, 4-tissue mean",
         from_pretrained(pangolin, "Pangolin mean of 4 tissues", "all"),
         from_pretrained(pangolin, "Pangolin mean of 4 tissues", "alternative_0.1_to_0.9"),
         "pretrained, no fitting"),
        ("Pangolin brain\nfine-tuned, mean of 3",
         subset_metrics(finetuned, PRETRAINED_CHROMS, False)["pearson"],
         subset_metrics(finetuned, PRETRAINED_CHROMS, True)["pearson"],
         "pretrained + fine-tuned"),
    ]

    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    positions = np.arange(len(rows))
    height = 0.33  # < 2 * offset, so adjacent fills keep a visible surface gap
    for offset, index, colour, name in (
        (0.18, 1, BLUE, "All sites (n = 23,474)"),
        (-0.18, 2, ORANGE, "Alternative sites, 0.1–0.9 (n = 11,344)"),
    ):
        values = [row[index] for row in rows]
        ax.barh(positions + offset, values, height=height, color=colour, label=name)
        for y, value in zip(positions + offset, values):
            ax.annotate(f"{value:.3f}", (value, y), textcoords="offset points",
                        xytext=(4, 0), va="center", fontsize=7, color=INK)

    ax.set_yticks(positions)
    ax.set_yticklabels([row[0] for row in rows], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.90)
    ax.set_xlabel("Pearson correlation with replicate-mean McSplicer usage")
    ax.set_title(
        "Held-out chr1 + chr3, replicate-mean target, identical sites for every bar",
        loc="left",
    )
    # Legend below the axes so it cannot sit on top of the longest bars.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    tidy(ax, grid_axis="x")
    for y, row in zip(positions, rows):
        ax.annotate(row[3], (0.895, y), ha="right", va="center", fontsize=6.8, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_model_families.png")
    plt.close(fig)


# --------------------------------------------------------------------------- fig 5
def figure_finetuning() -> None:
    """Fine-tuning on all sites against alternative sites, three metrics."""
    predictions = finetune_predictions()
    pangolin = pd.read_csv(RESULTS / "pretrained_metrics_pangolin_test_chr1_chr3.tsv", sep="\t")

    def zero_shot(metric: str, subset: str) -> float:
        row = pangolin[(pangolin["model"] == "Pangolin brain") & (pangolin["subset"] == subset)]
        return float(row.iloc[0][metric])

    names = ["zero-shot", "init 1", "init 2", "init 3", "mean of 3"]
    series = {}
    for subset_name, alternative, subset_key in (
        ("all", False, "all"),
        ("alt", True, "alternative_0.1_to_0.9"),
    ):
        for metric in ("pearson", "r2", "mae"):
            values = [zero_shot(metric, subset_key)]
            for name in names[1:]:
                values.append(
                    subset_metrics(predictions[name], PRETRAINED_CHROMS, alternative)[metric]
                )
            series[(subset_name, metric)] = values

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5))
    panels = [
        ("pearson", "Pearson", "a  Ranking: Pearson", None),
        ("r2", "R²", "b  Calibration: R²", 0.0),
        ("mae", "MAE", "c  Error: MAE (lower is better)", None),
    ]
    positions = np.arange(len(names))
    width = 0.32  # < 2 * offset, so adjacent fills keep a visible surface gap
    for ax, (metric, ylabel, title, zero_line) in zip(axes, panels):
        for offset, subset_name, colour, label, lift in (
            (0.18, "all", BLUE, "All sites (n = 23,474)", 3),
            (-0.18, "alt", ORANGE, "Alternative 0.1–0.9 (n = 11,344)", 13),
        ):
            values = series[(subset_name, metric)]
            ax.bar(positions + offset, values, width=width, color=colour, label=label)
            for x, value in zip(positions + offset, values):
                above = value >= 0
                # The two series are staggered vertically: on MAE the bars are nearly
                # equal, so equal offsets would overprint the two numbers.
                dy = lift if above else -10
                ax.annotate(
                    f"{value:.3f}", (x, value), textcoords="offset points",
                    xytext=(0, dy), ha="center", fontsize=6.6, color=INK,
                )
        if zero_line is not None:
            ax.axhline(zero_line, color=INK2, linewidth=1.0)
        ax.xaxis.set_major_locator(FixedLocator(positions))
        ax.set_xticklabels(names, fontsize=7, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        tidy(ax)
    axes[1].set_ylim(-1.35, 0.62)
    axes[0].set_ylim(0, 0.80)
    axes[2].set_ylim(0, 0.30)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.suptitle(
        "Fine-tuning the Pangolin brain usage head on our training chromosomes, scored on held-out chr1 + chr3",
        fontsize=9, x=0.005, ha="left", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig5_finetuning.png")
    plt.close(fig)


def main() -> None:
    figure_replicate_reliability()
    figure_context_length()
    figure_full_vs_masked()
    figure_model_families()
    figure_finetuning()
    for path in sorted(OUT.glob("fig*.png")):
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
