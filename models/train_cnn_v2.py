"""Train a context-aware CNN for quantitative acceptor usage.

The sequence array is memory-mapped and one-hot encoded one batch at a time,
so a full 2 kb or 10 kb run does not allocate the entire dataset as floats.
The default dilated residual model expands its receptive field until the
centre output can use the full requested context.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from analysis.evaluate import regression_metrics
from models.cnn_v2 import ModelConfig, build_model, codes_to_one_hot, predict_usage, usage_loss


class SequenceCodeDataset(Dataset):
    """Rows from a centred view of a memory-mapped nucleotide-code array."""

    def __init__(self, sequence_path: str | Path, context: int, rows: np.ndarray, targets: np.ndarray):
        self.sequence_path = str(sequence_path)
        store = np.load(self.sequence_path, mmap_mode="r")
        if store.ndim != 2:
            raise ValueError(f"sequence array must be 2D, got shape {store.shape}")
        if context <= 0 or context % 2 or context > store.shape[1]:
            raise ValueError(f"context must be positive, even, and <= {store.shape[1]}; got {context}")
        self.start = (store.shape[1] - context) // 2
        self.context = context
        self.rows = np.asarray(rows, dtype=np.int64)
        self.targets = np.asarray(targets, dtype=np.float32)
        if len(self.rows) != len(self.targets):
            raise ValueError("rows and targets must have the same length")
        if len(self.rows) and (self.rows.min() < 0 or self.rows.max() >= store.shape[0]):
            raise IndexError("sequence row is outside the stored array")
        self._store: np.ndarray | None = store

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["_store"] = None
        return state

    def _array(self) -> np.ndarray:
        if self._store is None:
            self._store = np.load(self.sequence_path, mmap_mode="r")
        return self._store

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        codes = np.array(self._array()[row, self.start : self.start + self.context], copy=True)
        return torch.from_numpy(codes), torch.tensor(self.targets[index], dtype=torch.float32)


def target_values(sites: pd.DataFrame, choice: str) -> np.ndarray:
    if choice == "mean":
        return sites[["usage_rep1", "usage_rep2"]].mean(axis=1).to_numpy(dtype=np.float32)
    return sites[f"usage_{choice}"].to_numpy(dtype=np.float32)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if requested == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS was requested but is not available")
    return torch.device(requested)


def split_rows(
    sites: pd.DataFrame,
    valid: np.ndarray,
    split: str,
    maximum: int | None,
    rng: np.random.Generator,
) -> np.ndarray:
    rows = np.flatnonzero(valid & (sites["split"].to_numpy() == split))
    if maximum is not None and len(rows) > maximum:
        rows = np.sort(rng.choice(rows, size=maximum, replace=False))
    return rows


def make_loader(
    sequence_path: str | Path,
    context: int,
    rows: np.ndarray,
    targets: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    dataset = SequenceCodeDataset(sequence_path, context, rows, targets[rows])
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def predict_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    progress: tqdm | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    actual: list[np.ndarray] = []
    predicted: list[np.ndarray] = []
    with torch.no_grad():
        for codes, target in loader:
            codes = codes.to(device, non_blocking=device.type == "cuda")
            prediction = predict_usage(model, codes_to_one_hot(codes)).cpu().numpy()
            actual.append(target.numpy())
            predicted.append(prediction)
            if progress is not None:
                progress.update(1)
    return np.concatenate(actual), np.concatenate(predicted)


def metric_bundle(actual: np.ndarray, predicted: np.ndarray) -> dict[str, dict[str, float | int]]:
    all_metrics = regression_metrics(actual, predicted)
    all_metrics["rmse"] = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    alternative = (actual >= 0.1) & (actual <= 0.9)
    alt_metrics = regression_metrics(actual[alternative], predicted[alternative])
    alt_metrics["rmse"] = (
        float(np.sqrt(np.mean((actual[alternative] - predicted[alternative]) ** 2)))
        if alternative.any()
        else float("nan")
    )
    return {"all": all_metrics, "alternative_0.1_to_0.9": alt_metrics}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--sites", default="data/processed/person_b_acceptors_all.splits.tsv.gz")
    ap.add_argument("--sequences", default="data/processed/person_b_acceptors_all.sequences.npy")
    ap.add_argument("--context", type=int, required=True, help="centred sequence length, e.g. 2000")
    ap.add_argument(
        "--visible-context",
        type=int,
        help="mask everything outside this many centred bases while keeping the full input length",
    )
    ap.add_argument(
        "--architecture", choices=["dilated", "deep", "local_global", "plain"], default="dilated"
    )
    deep = ap.add_argument_group("deep architecture (ignored by the other architectures)")
    deep.add_argument("--units-per-stage", type=int, default=4, help="residual units per dilation")
    deep.add_argument("--convs-per-unit", type=int, default=2, help="convolutions per residual unit")
    deep.add_argument("--norm", choices=["batch", "group"], default="group")
    deep.add_argument("--norm-groups", type=int, default=8)
    deep.add_argument(
        "--no-multi-scale-head",
        dest="multi_scale_head",
        action="store_false",
        help="read only the last stage instead of every stage's centre column",
    )
    deep.add_argument(
        "--positional-channels",
        type=int,
        default=0,
        help="relative-position input channels added to the one-hot sequence",
    )
    deep.add_argument("--separable", action="store_true", help="depthwise-separable convolutions")
    deep.add_argument(
        "--no-cap-receptive-field",
        dest="cap_receptive_field",
        action="store_false",
        help="keep doubling the last dilation past the context length",
    )
    ap.add_argument("--target", choices=["rep1", "rep2", "mean"], default="mean")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=None, help="auto: 128 <=400 bp, 64 <=2 kb, 16 otherwise")
    ap.add_argument("--validation-batch-size", type=int, default=None)
    ap.add_argument("--learning-rate", type=float, default=1e-3)
    ap.add_argument("--scheduler", choices=["none", "cosine"], default="none")
    ap.add_argument(
        "--select-by",
        choices=["mae", "pearson"],
        default="mae",
        help="validation metric used to pick the best checkpoint",
    )
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--kernel-size", type=int, default=11)
    ap.add_argument("--plain-layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument(
        "--max-sites-per-split",
        type=int,
        help="randomly cap each split for a smoke test; omit for the full dataset",
    )
    ap.add_argument("--no-progress", action="store_true", help="disable tqdm progress bars and ETA")
    ap.add_argument("--out", default=None, help="model checkpoint path")
    args = ap.parse_args()

    if args.epochs <= 0:
        ap.error("--epochs must be positive")
    if args.context <= 0 or args.context % 2:
        ap.error("--context must be a positive even integer")
    if args.max_sites_per_split is not None and args.max_sites_per_split <= 0:
        ap.error("--max-sites-per-split must be positive")

    try:
        model_config = ModelConfig(
            architecture=args.architecture,
            context=args.context,
            channels=args.channels,
            kernel_size=args.kernel_size,
            n_layers=args.plain_layers,
            dropout=args.dropout,
            visible_context=args.visible_context,
            units_per_stage=args.units_per_stage,
            convs_per_unit=args.convs_per_unit,
            norm=args.norm,
            norm_groups=args.norm_groups,
            multi_scale_head=args.multi_scale_head,
            positional_channels=args.positional_channels,
            separable=args.separable,
            cap_receptive_field=args.cap_receptive_field,
        )
    except ValueError as error:
        ap.error(str(error))
    visible_context = model_config.visible_context or model_config.context

    missing_inputs = [path for path in (Path(args.sites), Path(args.sequences)) if not path.exists()]
    if missing_inputs:
        missing = ", ".join(str(path) for path in missing_inputs)
        raise FileNotFoundError(
            f"training input(s) not found: {missing}. Generate the split table and sequence array "
            "with `python -m src.run_part_b --steps download extract split`, "
            "or copy the paired artifacts from your groupmate."
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    sites = pd.read_csv(args.sites, sep="\t", dtype={"chrom": str, "strand": str})
    store = np.load(args.sequences, mmap_mode="r")
    if len(store) != len(sites):
        raise ValueError(f"sequence rows ({len(store)}) do not match site rows ({len(sites)})")
    del store
    targets = target_values(sites, args.target)
    valid = np.isfinite(targets)
    rows = {
        split: split_rows(sites, valid, split, args.max_sites_per_split, rng)
        for split in ("train", "validation", "test")
    }
    if any(not len(split_rows_) for split_rows_ in rows.values()):
        raise ValueError("train, validation, and test must each contain at least one valid site")

    device = choose_device(args.device)
    batch_size = args.batch_size or (128 if args.context <= 400 else 64 if args.context <= 2000 else 16)
    validation_batch_size = args.validation_batch_size or batch_size * 2
    pin_memory = device.type == "cuda"
    train_loader = make_loader(
        args.sequences, args.context, rows["train"], targets, batch_size, True, args.num_workers, pin_memory
    )
    validation_loader = make_loader(
        args.sequences,
        args.context,
        rows["validation"],
        targets,
        validation_batch_size,
        False,
        args.num_workers,
        pin_memory,
    )
    test_loader = make_loader(
        args.sequences,
        args.context,
        rows["test"],
        targets,
        validation_batch_size,
        False,
        args.num_workers,
        pin_memory,
    )

    model = build_model(model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        if args.scheduler == "cosine"
        else None
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    model_receptive_field = int(model.receptive_field)
    if args.architecture in {"dilated", "deep", "local_global"} and model_receptive_field < args.context:
        raise AssertionError(f"{args.architecture} model does not cover the requested context")
    print(
        f"device={device} architecture={args.architecture} context={args.context:,} bp "
        f"visible_context={visible_context:,} bp "
        f"receptive_field={model_receptive_field:,} bp parameters={parameter_count:,} "
        f"sites(train/validation/test)={len(rows['train']):,}/{len(rows['validation']):,}/{len(rows['test']):,}",
        flush=True,
    )

    total_batches = args.epochs * (len(train_loader) + len(validation_loader))
    progress = None if args.no_progress else tqdm(
        total=total_batches,
        desc="train + validation",
        unit="batch",
        dynamic_ncols=True,
    )
    best_validation = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch: int | None = None
    history: list[dict] = []
    started = time.monotonic()
    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_sum = 0.0
            examples = 0
            for codes, target in train_loader:
                codes = codes.to(device, non_blocking=pin_memory)
                target = target.to(device, non_blocking=pin_memory)
                optimizer.zero_grad(set_to_none=True)
                loss = usage_loss(model(codes_to_one_hot(codes)), target)
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.item()) * len(target)
                examples += len(target)
                if progress is not None:
                    progress.update(1)
                    progress.set_postfix(epoch=f"{epoch}/{args.epochs}", loss=f"{loss_sum / examples:.4f}")

            validation_actual, validation_prediction = predict_loader(
                model, validation_loader, device, progress=progress
            )
            if scheduler is not None:
                scheduler.step()
            validation = metric_bundle(validation_actual, validation_prediction)
            validation_mae = float(validation["all"]["mae"])
            # Lower is better for both: MAE directly, Pearson negated.
            if args.select_by == "mae":
                selection_score = validation_mae
            else:
                pearson = float(validation["all"].get("pearson", float("nan")))
                selection_score = float("inf") if np.isnan(pearson) else -pearson
            epoch_summary = {
                "epoch": epoch,
                "train_loss": loss_sum / examples,
                "validation": validation,
            }
            history.append(epoch_summary)
            if selection_score < best_validation:
                best_validation = selection_score
                best_epoch = epoch
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            if progress is not None:
                progress.set_postfix(
                    epoch=f"{epoch}/{args.epochs}",
                    loss=f"{loss_sum / examples:.4f}",
                    val_mae=f"{validation_mae:.4f}",
                    best=f"{best_validation:.4f}",
                )
            else:
                print(
                    f"epoch {epoch:03d} train_loss={loss_sum / examples:.5f} "
                    f"validation_mae={validation_mae:.5f}",
                    flush=True,
                )
    finally:
        if progress is not None:
            progress.close()

    if best_state is None or best_epoch is None:
        raise RuntimeError("training did not produce a checkpoint")
    model.load_state_dict(best_state)
    mask_suffix = f"_visible{visible_context}bp" if model_config.visible_context is not None else ""
    output = Path(args.out or f"results/cnn_{args.context}bp_{args.target}_{args.architecture}{mask_suffix}_v2.pt")
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state": best_state,
        "model_config": model_config.to_dict(),
        "context": args.context,
        "target": args.target,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "receptive_field": model_receptive_field,
    }
    torch.save(checkpoint, output)

    test_progress = None if args.no_progress else tqdm(
        total=len(test_loader), desc="test evaluation", unit="batch", dynamic_ncols=True
    )
    try:
        test_actual, test_prediction = predict_loader(model, test_loader, device, progress=test_progress)
    finally:
        if test_progress is not None:
            test_progress.close()
    # Per-site predictions from the best checkpoint, for downstream analyses that
    # need to compare models site by site rather than only in aggregate.
    best_validation_actual, best_validation_prediction = predict_loader(model, validation_loader, device)
    prediction_frames = []
    for split_name, split_index, actual, predicted in (
        ("validation", rows["validation"], best_validation_actual, best_validation_prediction),
        ("test", rows["test"], test_actual, test_prediction),
    ):
        if len(split_index) != len(actual):
            raise RuntimeError(f"{split_name}: {len(split_index)} rows but {len(actual)} predictions")
        frame = sites.iloc[split_index][["site_id", "chrom"]].reset_index(drop=True)
        frame["split"] = split_name
        frame["target"] = actual
        frame["prediction"] = predicted
        prediction_frames.append(frame)
    predictions_path = Path(f"{output.with_suffix('')}_predictions.tsv.gz")
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        predictions_path, sep="\t", index=False, float_format="%.6f"
    )

    elapsed = time.monotonic() - started
    summary = {
        "context": args.context,
        "visible_context": visible_context,
        "target": args.target,
        "architecture": args.architecture,
        "model_config": model_config.to_dict(),
        "receptive_field": model_receptive_field,
        "dilations": list(getattr(model, "dilations", [])),
        "parameters": parameter_count,
        "device": str(device),
        "batch_size": batch_size,
        "validation_batch_size": validation_batch_size,
        "learning_rate": args.learning_rate,
        "scheduler": args.scheduler,
        "select_by": args.select_by,
        "seed": args.seed,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "elapsed_seconds": elapsed,
        "n_train": len(rows["train"]),
        "n_validation": len(rows["validation"]),
        "n_test": len(rows["test"]),
        "validation": history[best_epoch - 1]["validation"],
        "test": metric_bundle(test_actual, test_prediction),
        "history": history,
        "checkpoint": str(output),
        "predictions": str(predictions_path),
    }
    if hasattr(model, "local_receptive_field"):
        summary["local_receptive_field"] = int(model.local_receptive_field)
    summary_path = output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "history"}, indent=2))
    print(f"summary -> {summary_path}")


if __name__ == "__main__":
    main()
