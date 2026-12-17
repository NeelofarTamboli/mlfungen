"""Compare trained CNNs with the local baselines and the pretrained SpliceAI / Pangolin scores.

Test sets:
    * ``test_all``: every test chromosome (chr1, chr3, chr5, chr7, chr9); CNNs, local baselines and
      fine-tuned Pangolin checkpoints.
    * ``test_chr1_chr3``: the chr1 + chr3 test sites (23,474), the rows on which SpliceAI and
      zero-shot Pangolin were scored (``models.pretrained_baselines``). Those per-site scores are not
      stored here, so their metrics are read from the ``--pretrained-metrics`` tables. The site IDs
      and usage values of these rows are identical in the chr1-4 and genome-wide tables, so the
      metrics are computed on the same sites and the same target.

Models scored from weights:
    * ``--checkpoints``: `models.train_cnn_v2` CNNs.
    * ``--pangolin-checkpoints``: `models.finetune_pangolin` checkpoints. Unlike the zero-shot
      scores, these are run here, so they appear in both test sets. Give several folds of one tissue
      and their mean is added as an extra ``_ensemble{k}fold`` column, which is how the published
      Pangolin baseline was scored (three folds averaged).

The CNNs and local baselines are all trained on the genome-wide training chromosomes (validation chr2,
chr4). Metrics come from ``analysis.evaluate.evaluate_predictions`` (all sites and usage 0.1-0.9).

    python -m models.compare_models_v2 --checkpoints results/cnn_2000bp_mean_dilated_v2.pt
    python -m models.compare_models_v2 --checkpoints results/cnn_10000bp_mean_deep_v2.pt \
        --pangolin-checkpoints results/pangolin_finetuned_brain_fold{1,2,3}_mean.pt --device cuda
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.evaluate import evaluate_predictions
from models.cnn_v2 import build_model, codes_to_one_hot, config_from_checkpoint, predict_usage
from models.finetune_pangolin import PangolinSiteDataset, PangolinUsage
from src.config import REPO_ROOT
from src.extract_sequences import load_context

PRETRAINED_CHROMS = ["chr1", "chr3"]
#: Metrics tables for models scored elsewhere, read in order and concatenated.
PRETRAINED_METRICS = [
    "results/pretrained_metrics_test_chr1_chr3.tsv",
    "results/pretrained_metrics_pangolin_test_chr1_chr3.tsv",
]


def cnn_predictions(
    checkpoint: Path,
    sequences: Path,
    batch_size: int = 128,
    device: torch.device | str = "cpu",
) -> tuple[str, np.ndarray]:
    """Predicted usage for every row of the sequence array, using a train_cnn checkpoint.

    A long-context model over the whole array is slow on a CPU (roughly two hours
    for the 10 kb models), so pass ``device="cuda"`` when a GPU is available.
    """
    device = torch.device(device)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = config_from_checkpoint(saved)
    context = config.context
    model = build_model(config)
    model.load_state_dict(saved["model_state"])
    model.eval()
    model.to(device)
    codes = load_context(sequences, context)
    out = np.empty(len(codes), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(codes), batch_size):
            batch = torch.from_numpy(np.array(codes[start:start + batch_size], copy=True))
            predicted = predict_usage(model, codes_to_one_hot(batch).to(device))
            out[start:start + batch_size] = predicted.cpu().numpy()
    column = f"prediction_cnn_{context}bp_{config.architecture}"
    if config.visible_context is not None:
        column += f"_visible{config.visible_context}bp"
    return column, out


def pangolin_predictions(
    checkpoint: Path,
    sequences: Path,
    batch_size: int = 32,
    device: torch.device | str = "cpu",
) -> tuple[str, np.ndarray]:
    """Predicted usage for every row of the sequence array, using a finetune_pangolin checkpoint.

    `PangolinSiteDataset` supplies the 10,001 bp input the network needs, so the window is cut or
    N-padded here exactly as it was during fine-tuning. Constructing `PangolinUsage` reloads the
    published weights from ``external/Pangolin`` before the checkpoint overwrites them, so that
    directory has to be present.
    """
    device = torch.device(device)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = PangolinUsage(saved["tissue"], saved["fold"])
    model.load_state_dict(saved["model_state"])
    model.eval()
    model.to(device)
    rows = len(np.load(sequences, mmap_mode="r"))
    dataset = PangolinSiteDataset(sequences, np.arange(rows), np.zeros(rows, dtype=np.float32))
    out = np.empty(rows, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, rows, batch_size):
            stop = min(start + batch_size, rows)
            codes = torch.stack([dataset[i][0] for i in range(start, stop)])
            logits = model(codes_to_one_hot(codes).to(device))
            out[start:stop] = torch.sigmoid(logits).cpu().numpy()
    return f"prediction_pangolin_finetuned_{saved['tissue']}_fold{saved['fold']}", out


def add_pangolin_ensembles(table: pd.DataFrame, columns: list[str]) -> list[str]:
    """Add a mean-of-folds column for every tissue scored with more than one fold.

    The published zero-shot baseline averages three folds, so averaging ours keeps the two
    comparable. Returns the names of the columns added.
    """
    added = []
    tissues: dict[str, list[str]] = {}
    for column in columns:
        tissue = column.removeprefix("prediction_pangolin_finetuned_").rsplit("_fold", 1)[0]
        tissues.setdefault(tissue, []).append(column)
    for tissue, folds in tissues.items():
        if len(folds) < 2:
            continue
        name = f"prediction_pangolin_finetuned_{tissue}_ensemble{len(folds)}fold"
        table[name] = table[sorted(folds)].mean(axis=1)
        added.append(name)
    return added


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", nargs="+", default=[], help="train_cnn_v2 .pt files")
    ap.add_argument(
        "--pangolin-checkpoints",
        nargs="+",
        default=[],
        help="finetune_pangolin .pt files; several folds of one tissue are also averaged",
    )
    ap.add_argument("--baseline-predictions", default="data/processed/baseline_predictions_all.tsv.gz")
    ap.add_argument("--sequences", default="data/processed/person_b_acceptors_all.sequences.npy")
    ap.add_argument("--pretrained-metrics", nargs="+", default=PRETRAINED_METRICS)
    ap.add_argument("--predictions-out", default="data/processed/model_predictions_all_v2.tsv.gz")
    ap.add_argument("--out", default="results/model_comparison_v2.tsv")
    ap.add_argument("--device", default="cpu", help="torch device for the forward passes, e.g. cuda")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument(
        "--pangolin-batch-size",
        type=int,
        default=32,
        help="smaller than --batch-size because every Pangolin input is 10,001 bp",
    )
    a = ap.parse_args()
    if not a.checkpoints and not a.pangolin_checkpoints:
        ap.error("give --checkpoints, --pangolin-checkpoints, or both")
    root = lambda p: Path(p) if Path(p).is_absolute() else REPO_ROOT / p

    table = pd.read_csv(root(a.baseline_predictions), sep="\t", dtype={"chrom": str, "strand": str})
    if not (table["sequence_row"].to_numpy() == np.arange(len(table))).all():
        raise ValueError("baseline prediction rows are not in sequence-array order")
    for checkpoint in a.checkpoints:
        column, values = cnn_predictions(
            root(checkpoint), root(a.sequences), batch_size=a.batch_size, device=a.device
        )
        if len(values) != len(table):
            raise ValueError(f"{checkpoint}: {len(values)} predictions for {len(table)} sites")
        table[column] = values
    pangolin_columns = []
    for checkpoint in a.pangolin_checkpoints:
        column, values = pangolin_predictions(
            root(checkpoint), root(a.sequences), batch_size=a.pangolin_batch_size, device=a.device
        )
        if len(values) != len(table):
            raise ValueError(f"{checkpoint}: {len(values)} predictions for {len(table)} sites")
        if column in table:
            raise ValueError(f"{checkpoint}: {column} was already scored; the same fold was given twice")
        table[column] = values
        pangolin_columns.append(column)
    add_pangolin_ensembles(table, pangolin_columns)
    columns = [c for c in table if c.startswith("prediction_")]

    frames = []
    for name, rows in (("test_all", table), ("test_chr1_chr3", table[table["chrom"].isin(PRETRAINED_CHROMS)])):
        m = evaluate_predictions(rows, columns, target_column="target", split="test")
        m.insert(0, "test_set", name)
        m["source"] = "this run (trained on genome-wide training chromosomes)"
        frames.append(m)

    seen_pretrained: set[tuple[str, str]] = set()
    for metrics_file in a.pretrained_metrics:
        pretrained = root(metrics_file)
        if not pretrained.exists():
            continue
        p = pd.read_csv(pretrained, sep="\t")
        p = p[~p["model"].isin(["Training mean", "Ridge regression", "Gradient boosting"])]  # chr2-trained versions
        # The tables overlap (both carry SpliceAI-era rows), so keep the first file's copy.
        p = p[[key not in seen_pretrained for key in zip(p["subset"], p["model"])]]
        if not len(p):
            continue
        seen_pretrained.update(zip(p["subset"], p["model"]))
        expected = frames[1].groupby("subset")["n_sites"].first()
        mismatch = p[p["n_sites"] != p["subset"].map(expected)]
        if len(mismatch):
            raise ValueError(f"{pretrained.name}: metrics are on different sites:\n{mismatch}")
        frames.append(pd.DataFrame({
            "test_set": "test_chr1_chr3", "split": "test", "site_type": "acceptor", "subset": p["subset"],
            "model": p["model"], "n_sites": p["n_sites"], "pearson": p["pearson"], "spearman": p["spearman"],
            "r2": p["r2"], "mae": p["mae"], "source": [f"{pretrained.name}: {t}" for t in p["score_type"]],
        }))

    out = pd.concat(frames, ignore_index=True)
    root(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(root(a.out), sep="\t", index=False, float_format="%.4f")
    keep = ["site_id", "chrom", "split", "target", *columns]
    table[keep].to_csv(root(a.predictions_out), sep="\t", index=False, float_format="%.6g")
    print(out.drop(columns=["split", "site_type", "source"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"metrics -> {a.out}\npredictions -> {a.predictions_out}")


if __name__ == "__main__":
    main()
