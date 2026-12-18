"""Build the publication comparison table for the final report.

One tidy table of every model we can score, on the two test sets that exist:

    test_chr1_chr3  chr1 + chr3 only -- 23,474 sites, 11,344 alternative.
                    The only set on which *every* model family can be compared,
                    because SpliceAI and zero-shot Pangolin were scored on these
                    rows alone (`models.pretrained_baselines`).
    test_all        all five held-out chromosomes (chr1, 3, 5, 7, 9) -- 42,738
                    sites, 20,693 alternative. Covers the models we hold weights
                    or per-site predictions for; SpliceAI and zero-shot Pangolin
                    are absent by construction.

Rows from the two test sets are never mixed in a single ranking: the `test_set`
column is part of the key, not a footnote.

Baselines: the final comparison uses the **genome-wide refit**
(`results/baseline_metrics_all.tsv`, trained on the genome-wide training
chromosomes, validated on chr2 + chr4). The earlier chr2-only fit
(`results/baseline_metrics_chr1-4.tsv`, 10,872 training sites) is carried in the
output with `trained_on = "chr2 only (superseded)"` so the two can be told apart,
and is excluded from `headline`. Both are scored on identical test rows; they
differ only in how much data the baseline itself saw.

The target is the replicate mean, `(usage_rep1 + usage_rep2) / 2`, everywhere.
The alternative subset is `0.1 <= target <= 0.9`, inclusive, everywhere.

    python -m analysis.final_table
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis.evaluate import regression_metrics

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ALL_CHROMS = ["chr1", "chr3", "chr5", "chr7", "chr9"]
PRETRAINED_CHROMS = ["chr1", "chr3"]

GENOME_WIDE = "genome-wide training chromosomes (validation chr2 + chr4)"
PRETRAINED = "published weights, not fitted to our labels"
FINETUNED = "published weights + fine-tuned on our training chromosomes"

#: display name -> (model key in model_comparison.tsv, class, score type)
CNN_ROWS = [
    ("Training mean", "mean", "baseline", "usage"),
    ("Ridge, local features", "ridge", "baseline", "usage"),
    ("Gradient boosting, local features", "gradient_boosting", "baseline", "usage"),
    ("CNN 80 bp dilated", "cnn_80bp_dilated", "CNN", "usage"),
    ("CNN 80 bp deep", "cnn_80bp_deep", "CNN", "usage"),
    ("CNN 400 bp dilated", "cnn_400bp_dilated", "CNN", "usage"),
    ("CNN 400 bp dilated, visible 80 bp", "cnn_400bp_dilated_visible80bp", "CNN (masked)", "usage"),
    ("CNN 400 bp local_global", "cnn_400bp_local_global", "CNN", "usage"),
    ("CNN 400 bp deep", "cnn_400bp_deep", "CNN", "usage"),
    ("CNN 2 kb local_global", "cnn_2000bp_local_global", "CNN", "usage"),
    ("CNN 2 kb deep", "cnn_2000bp_deep", "CNN", "usage"),
    ("CNN 10 kb local_global", "cnn_10000bp_local_global", "CNN", "usage"),
    ("CNN 10 kb deep", "cnn_10000bp_deep", "CNN", "usage"),
    ("CNN 10 kb deep, visible 2 kb", "cnn_10000bp_deep_visible2000bp", "CNN (masked)", "usage"),
    ("CNN 10 kb deep, visible 400 bp", "cnn_10000bp_deep_visible400bp", "CNN (masked)", "usage"),
]

#: runs that never reached model_comparison.tsv; read from their own result file
JSON_ROWS = [
    ("CNN 2 kb dilated", "2000bp_mean_dilated", "CNN"),
    ("CNN 10 kb dilated", "10000bp_mean_dilated", "CNN"),
    ("CNN 10 kb dilated, visible 2 kb", "10000bp_mean_dilated_visible2000bp", "CNN (masked)"),
]

ALT = "alternative_0.1_to_0.9"


def _row(test_set, model, model_class, trained_on, score_type, source, all_metrics, alt_metrics):
    return {
        "test_set": test_set,
        "model": model,
        "model_class": model_class,
        "trained_on": trained_on,
        "score_type": score_type,
        "n_all": all_metrics.get("n_sites"),
        "pearson": all_metrics.get("pearson"),
        "spearman": all_metrics.get("spearman"),
        "r2": all_metrics.get("r2"),
        "mae": all_metrics.get("mae"),
        "n_alt": alt_metrics.get("n_sites"),
        "pearson_alt": alt_metrics.get("pearson"),
        "spearman_alt": alt_metrics.get("spearman"),
        "r2_alt": alt_metrics.get("r2"),
        "mae_alt": alt_metrics.get("mae"),
        "source": source,
    }


def _from_tidy(frame: pd.DataFrame, mask) -> tuple[dict, dict]:
    """Split a tidy metrics frame into its all-sites and alternative-subset rows."""
    out = []
    for subset in ("all", ALT):
        rows = frame[mask & (frame["subset"] == subset)]
        if rows.empty:
            out.append({})
            continue
        row = rows.iloc[0]
        out.append({
            "n_sites": int(row["n_sites"]),
            **{k: (None if pd.isna(row[k]) else float(row[k]))
               for k in ("pearson", "spearman", "r2", "mae")},
        })
    return out[0], out[1]


def finetuned_frames() -> dict[str, pd.DataFrame]:
    frames, out = {}, {}
    for fold in (1, 2, 3):
        path = RESULTS / f"pangolin_finetuned_brain_fold{fold}_mean_predictions.tsv.gz"
        if not path.exists():
            raise SystemExit(
                f"missing {path.name}; fetch it from branch "
                "results/pangolin-finetune-brain-fold1 first"
            )
        frame = pd.read_csv(path, sep="\t")
        frame = frame[frame["split"] == "test"]
        frames[fold] = frame.set_index("site_id")
        out[f"Pangolin brain fine-tuned, init {fold}"] = frame
    shared = frames[1].index
    for fold in (2, 3):
        shared = shared.intersection(frames[fold].index)
    mean = frames[1].loc[shared, ["chrom", "target"]].copy()
    mean["prediction"] = sum(frames[f].loc[shared, "prediction"] for f in (1, 2, 3)) / 3
    out["Pangolin brain fine-tuned, mean of 3 inits"] = mean.reset_index()
    return out


def build() -> pd.DataFrame:
    comparison = pd.read_csv(RESULTS / "model_comparison.tsv", sep="\t")
    rows: list[dict] = []

    # --- CNNs and the genome-wide baselines, both test sets -------------------
    for test_set in ("test_chr1_chr3", "test_all"):
        scoped = comparison[comparison["test_set"] == test_set]
        for name, key, model_class, score_type in CNN_ROWS:
            trained = GENOME_WIDE
            all_metrics, alt_metrics = _from_tidy(scoped, scoped["model"] == key)
            if not all_metrics:
                continue
            rows.append(_row(test_set, name, model_class, trained, score_type,
                             "results/model_comparison.tsv", all_metrics, alt_metrics))
        for name, stem, model_class in JSON_ROWS:
            if test_set != "test_all":
                continue  # these runs have no stored per-site predictions
            result = json.loads((RESULTS / f"cnn_{stem}_v2.json").read_text())
            rows.append(_row(
                test_set, name, model_class, GENOME_WIDE, "usage",
                f"results/cnn_{stem}_v2.json",
                {"n_sites": result["n_test"], **{k: result["test"]["all"][k]
                                                 for k in ("pearson", "spearman", "r2", "mae")}},
                {"n_sites": result["test"][ALT]["n_sites"],
                 **{k: result["test"][ALT][k] for k in ("pearson", "spearman", "r2", "mae")}},
            ))

    # --- superseded chr2-only baseline fit -----------------------------------
    legacy = pd.read_csv(RESULTS / "baseline_metrics_chr1-4.tsv", sep="\t")
    for name, key in (("Training mean", "mean"), ("Ridge, local features", "ridge"),
                      ("Gradient boosting, local features", "gradient_boosting")):
        all_metrics, alt_metrics = _from_tidy(legacy, legacy["model"] == key)
        rows.append(_row("test_chr1_chr3", name, "baseline", "chr2 only (superseded)", "usage",
                         "results/baseline_metrics_chr1-4.tsv", all_metrics, alt_metrics))

    # --- pretrained, chr1 + chr3 only ----------------------------------------
    spliceai = pd.read_csv(RESULTS / "pretrained_metrics_test_chr1_chr3.tsv", sep="\t")
    all_metrics, alt_metrics = _from_tidy(spliceai, spliceai["model"] == "SpliceAI")
    rows.append(_row("test_chr1_chr3", "SpliceAI", "pretrained", PRETRAINED,
                     "splice-site probability", "results/pretrained_metrics_test_chr1_chr3.tsv",
                     all_metrics, alt_metrics))

    pangolin = pd.read_csv(RESULTS / "pretrained_metrics_pangolin_test_chr1_chr3.tsv", sep="\t")
    for tissue in ("heart", "liver", "brain", "testis"):
        name = f"Pangolin {tissue}"
        all_metrics, alt_metrics = _from_tidy(pangolin, pangolin["model"] == name)
        rows.append(_row("test_chr1_chr3", f"{name} (zero-shot)", "pretrained", PRETRAINED,
                         "usage", "results/pretrained_metrics_pangolin_test_chr1_chr3.tsv",
                         all_metrics, alt_metrics))
    all_metrics, alt_metrics = _from_tidy(pangolin, pangolin["model"] == "Pangolin mean of 4 tissues")
    rows.append(_row("test_chr1_chr3", "Pangolin mean of 4 tissues (zero-shot)", "pretrained",
                     PRETRAINED, "usage",
                     "results/pretrained_metrics_pangolin_test_chr1_chr3.tsv",
                     all_metrics, alt_metrics))

    # --- fine-tuned Pangolin, recomputed from committed per-site predictions --
    for name, frame in finetuned_frames().items():
        for test_set, chroms in (("test_chr1_chr3", PRETRAINED_CHROMS), ("test_all", ALL_CHROMS)):
            scoped = frame[frame["chrom"].isin(chroms)]
            alt = scoped[scoped["target"].between(0.1, 0.9, inclusive="both")]
            rows.append(_row(
                test_set, name, "fine-tuned", FINETUNED, "usage",
                "recomputed from results/pangolin_finetuned_brain_fold*_mean_predictions.tsv.gz",
                regression_metrics(scoped["target"], scoped["prediction"]),
                regression_metrics(alt["target"], alt["prediction"]),
            ))

    table = pd.DataFrame(rows)
    table["headline"] = table["trained_on"] != "chr2 only (superseded)"
    order = {"test_chr1_chr3": 0, "test_all": 1}
    table = table.sort_values(
        ["test_set", "pearson"],
        key=lambda s: s.map(order) if s.name == "test_set" else s,
        ascending=[True, False],
        na_position="last",
    ).reset_index(drop=True)
    return table


def to_markdown(table: pd.DataFrame) -> str:
    captions = {
        "test_chr1_chr3": (
            "### Table 1 — held-out chr1 + chr3 (23,474 sites; 11,344 alternative)\n\n"
            "Every model family on identical rows with an identical target. This is the only "
            "test set on which SpliceAI and zero-shot Pangolin can be compared with the rest.\n"
        ),
        "test_all": (
            "### Table 2 — all five held-out chromosomes (42,738 sites; 20,693 alternative)\n\n"
            "chr1, chr3, chr5, chr7 and chr9. SpliceAI and zero-shot Pangolin were never scored "
            "on these rows, so they do not appear; **do not rank Table 2 against Table 1**.\n"
        ),
    }
    out = []
    for test_set, caption in captions.items():
        scoped = table[(table["test_set"] == test_set) & table["headline"]]
        out.append(caption)
        out.append("| Model | Trained on | Score | Pearson | Spearman | R² | MAE | "
                   "Pearson (alt) | Spearman (alt) | R² (alt) | MAE (alt) |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for _, row in scoped.iterrows():
            trained = {GENOME_WIDE: "our labels, genome-wide", PRETRAINED: "pretrained only",
                       FINETUNED: "pretrained + fine-tuned"}[row["trained_on"]]
            cells = [row["model"], trained, row["score_type"]]
            for key in ("pearson", "spearman", "r2", "mae",
                        "pearson_alt", "spearman_alt", "r2_alt", "mae_alt"):
                cells.append("–" if pd.isna(row[key]) else f"{row[key]:.4f}")
            out.append("| " + " | ".join(cells) + " |")
        out.append("")
    superseded = table[~table["headline"]]
    out.append("### Superseded baseline fit (not used in the final comparison)\n")
    out.append("Trained on chr2 alone (10,872 sites) and validated on chr4, from the November "
               "pretrained-baseline report. Scored on the **same** 23,474 chr1+chr3 rows as "
               "Table 1, so the gap is the baseline's training data, not the test set.\n")
    out.append("| Model | Pearson | Spearman | R² | MAE | Pearson (alt) | R² (alt) | MAE (alt) |")
    out.append("|---|---|---|---|---|---|---|---|")
    for _, row in superseded.iterrows():
        cells = [row["model"]]
        for key in ("pearson", "spearman", "r2", "mae", "pearson_alt", "r2_alt", "mae_alt"):
            cells.append("–" if pd.isna(row[key]) else f"{row[key]:.4f}")
        out.append("| " + " | ".join(cells) + " |")
    out.append("")
    return "\n".join(out)


def main() -> None:
    table = build()
    tsv = RESULTS / "final_comparison_table.tsv"
    table.to_csv(tsv, sep="\t", index=False, float_format="%.6g")
    markdown = RESULTS / "final_comparison_table.md"
    markdown.write_text(
        "# Final comparison table\n\n"
        "Generated by `python -m analysis.final_table`. Target: replicate mean "
        "`(usage_rep1 + usage_rep2) / 2`. Alternative subset: `0.1 <= target <= 0.9`, inclusive.\n\n"
        + to_markdown(table)
    )
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n-> {tsv.relative_to(ROOT)}\n-> {markdown.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
