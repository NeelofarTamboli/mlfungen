"""Fine-tune pretrained Pangolin on our quantitative acceptor-usage labels.

Pangolin (Zeng & Li 2022) already predicts splice-site usage from sequence, and scores
0.60 Pearson on our test sites with no training at all (see
`results/pretrained_metrics_pangolin_test_chr1_chr3.tsv`). This script starts from those
published weights and continues training on our K562/HepG2 usage targets, so the gain
from adapting the model to our labels can be read off against the zero-shot baseline on
exactly the same rows.

Everything that is not Pangolin-specific matches `models/train_cnn_v2.py`: the same split
table, the same `--target mean` labels, the same binary cross-entropy (`usage_loss`), the
same best-checkpoint selection, and the same checkpoint / predictions / JSON summary
outputs, so the numbers line up with the window sweep.

Four Pangolin-specific details:

1.  *Input length is 10,001, not 10,000.* The network's receptive field is
    ``CL = 2 * sum(AR * (W - 1)) = 10,000`` and `forward` crops ``CL / 2`` from each side,
    so the output length is ``input_length - 10,000``. Our stored sequence array is exactly
    10,000 wide, which would leave no output column at all. ``PangolinSiteDataset`` appends
    one N code on the right (N one-hot encodes to zeros, so it contributes nothing), which
    puts the first exonic base at the single surviving output column. Pass a wider array,
    e.g. one built with ``models.pretrained_baselines.site_codes``, and the window is cut
    exactly instead. `results/pretrained_offsets_pangolin_test_chr1_chr3.tsv` confirms this
    centring: offset 0 has mean usage 0.75, offsets +-1 have 0.000x.

2.  *One head, no sigmoid.* Each ``final.{fold}.{m}.3.v2`` file is a full network, but only
    output ``m`` of it was trained. The usage outputs are m = 1, 3, 5, 7 (heart, liver,
    brain, testis), whose heads are ``conv_last2, conv_last4, conv_last6, conv_last8``.
    ``PangolinUsage`` runs the trunk and that one head and returns the raw logit, which is
    what `usage_loss` wants. The p_splice outputs are 2-way softmaxes rather than a usage
    scalar, so they are not offered here.

3.  *BatchNorm.* The trunk has 32 BatchNorm1d layers whose running statistics came from
    much larger batches than the 16 sites that fit at 10 kb. By default they are kept in
    eval mode during training (their affine parameters still train); ``--update-bn-stats``
    turns that off.

4.  *Learning rate.* Zero-shot Pangolin already sits near a good solution, so the trunk
    gets a low rate (1e-4) and the head a higher one (1e-3). ``--freeze-trunk-epochs``
    trains the head alone for the first epochs, as a linear probe.

Note on splits: our train split (chr10-22, chrX) and validation split (chr2, chr4) are
chromosomes Pangolin itself was trained on -- only chr1, 3, 5, 7 and 9 were held out by
Zeng & Li. The test metrics are therefore honest, but validation metrics are optimistic
for this model in a way they are not for our CNNs, so use them for early stopping only,
not for cross-model comparison.

    python -m models.finetune_pangolin --tissue brain --epochs 5
    python -m models.finetune_pangolin --tissue brain --fold 2 --max-sites-per-split 2000

On the L4 the default batch of 16 runs about 139 sites/s in bfloat16 (roughly 11 minutes per
training epoch) and peaks at 0.7 GiB; batches of 32 and 64 were measured slower, so the small
batch costs nothing here.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from models.cnn_v2 import codes_to_one_hot, usage_loss
from models.train_cnn_v2 import choose_device, metric_bundle, split_rows, target_values
from src.config import REPO_ROOT

FLANK = 5000
#: Sequence length that leaves exactly one output column after Pangolin's internal crop.
INPUT_LENGTH = 2 * FLANK + 1
N_CODE = 4  # matches the dataset codebook: A,C,G,T,N -> 0..4
#: Usage outputs of the published models: tissue -> (model number m, conv_last index).
USAGE_HEADS = {"heart": (1, 2), "liver": (3, 4), "brain": (5, 6), "testis": (7, 8)}


class PangolinSiteDataset(Dataset):
    """Rows of a memory-mapped code array, cut or padded to Pangolin's 10,001 bp input.

    The stored array is centred so that column ``width // 2`` is the first exonic base.
    A 10,000-wide array is one base short of a usable input, so a single N is appended;
    anything 10,002 or wider is cut exactly around the junction.
    """

    def __init__(self, sequence_path: str | Path, rows: np.ndarray, targets: np.ndarray):
        self.sequence_path = str(sequence_path)
        store = np.load(self.sequence_path, mmap_mode="r")
        if store.ndim != 2:
            raise ValueError(f"sequence array must be 2D, got shape {store.shape}")
        width = store.shape[1]
        if width == INPUT_LENGTH:
            self.start, self.pad = 0, 0
        elif width == 2 * FLANK:
            # One base short: take the whole row and pad the right edge with N.
            self.start, self.pad = 0, 1
        elif width >= 2 * FLANK + 2:
            self.start, self.pad = width // 2 - FLANK, 0
        else:
            raise ValueError(
                f"stored sequences are {width} bp; Pangolin needs {INPUT_LENGTH} bp of context "
                f"(a {2 * FLANK} bp array is padded with one N, {2 * FLANK + 2} bp or more is cut exactly)"
            )
        self.length = INPUT_LENGTH - self.pad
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
        codes = np.array(self._array()[row, self.start : self.start + self.length], copy=True)
        if self.pad:
            codes = np.concatenate([codes, np.full(self.pad, N_CODE, dtype=codes.dtype)])
        return torch.from_numpy(codes), torch.tensor(self.targets[index], dtype=torch.float32)


class PangolinUsage(nn.Module):
    """Pretrained Pangolin trunk plus one usage head, emitting a centre-position logit.

    Reproduces `pangolin.model.Pangolin.forward` up to the skip connections and the crop,
    then applies the single-channel head for the requested tissue without its sigmoid.
    """

    def __init__(self, tissue: str, fold: int, weights_dir: Path | None = None):
        super().__init__()
        if tissue not in USAGE_HEADS:
            raise ValueError(f"tissue must be one of {sorted(USAGE_HEADS)}, got {tissue!r}")
        if fold not in (1, 2, 3):
            raise ValueError(f"fold must be 1, 2 or 3, got {fold}")
        pangolin_root = REPO_ROOT / "external" / "Pangolin"
        if str(pangolin_root) not in sys.path:
            sys.path.insert(0, str(pangolin_root))
        from pangolin.model import AR, L, W
        from pangolin.model import Pangolin as Net

        model_number, head_index = USAGE_HEADS[tissue]
        directory = Path(weights_dir) if weights_dir else pangolin_root / "pangolin" / "models"
        checkpoint = directory / f"final.{fold}.{model_number}.3.v2"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Pangolin weights not found: {checkpoint}")
        net = Net(L, W, AR)
        net.load_state_dict(torch.load(checkpoint, map_location="cpu"))

        self.tissue, self.fold, self.model_number = tissue, fold, model_number
        self.conv1 = net.conv1
        self.skip = net.skip
        self.resblocks = net.resblocks
        self.convs = net.convs
        self.head = getattr(net, f"conv_last{head_index}")
        if self.head.out_channels != 1:
            raise AssertionError(f"conv_last{head_index} is not a single-channel usage head")
        self.crop = int(2 * np.sum(AR * (W - 1))) // 2  # CL / 2, removed from each side
        self.receptive_field = 2 * self.crop + 1

    def freeze_trunk(self, frozen: bool) -> None:
        """Train the head alone (linear probe) or the whole network."""
        for module in (self.conv1, self.skip, self.resblocks, self.convs):
            for parameter in module.parameters():
                parameter.requires_grad_(not frozen)

    def eval_batch_norm(self) -> None:
        """Keep the pretrained running statistics; call after `.train()` each epoch."""
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.conv1(x)
        skip = self.skip(conv)
        j = 0
        for i, block in enumerate(self.resblocks):
            conv = block(conv)
            if (i + 1) % 4 == 0 or (i + 1) == len(self.resblocks):
                skip = skip + self.convs[j](conv)
                j += 1
        skip = F.pad(skip, (-self.crop, -self.crop))
        if skip.shape[-1] < 1:
            raise ValueError(
                f"input of {x.shape[-1]} bp leaves no output column; Pangolin needs at least {self.receptive_field} bp"
            )
        logits = self.head(skip)
        return logits[:, 0, logits.shape[-1] // 2]


def make_loader(
    sequence_path: str | Path,
    rows: np.ndarray,
    targets: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    dataset = PangolinSiteDataset(sequence_path, rows, targets[rows])
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    autocast_enabled: bool,
    progress: tqdm | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Usage predictions for one loader.

    Mirrors `train_cnn_v2.predict_loader`, but casts the logits back to float32 before
    numpy, which has no bfloat16 dtype.
    """
    model.eval()
    actual: list[np.ndarray] = []
    predicted: list[np.ndarray] = []
    with torch.no_grad():
        for codes, target in loader:
            codes = codes.to(device, non_blocking=device.type == "cuda")
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                logits = model(codes_to_one_hot(codes))
            predicted.append(torch.sigmoid(logits.float()).cpu().numpy())
            actual.append(target.numpy())
            if progress is not None:
                progress.update(1)
    return np.concatenate(actual), np.concatenate(predicted)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", default="data/processed/person_b_acceptors_all.splits.tsv.gz")
    ap.add_argument("--sequences", default="data/processed/person_b_acceptors_all.sequences.npy")
    ap.add_argument("--tissue", choices=sorted(USAGE_HEADS), default="brain", help="which published usage head to start from")
    ap.add_argument("--fold", type=int, choices=[1, 2, 3], default=1, help="which of the three published folds")
    ap.add_argument("--weights-dir", default=None, help="directory holding final.{fold}.{m}.3.v2 (default: external/Pangolin)")
    ap.add_argument("--target", choices=["rep1", "rep2", "mean"], default="mean")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--validation-batch-size", type=int, default=None, help="default: twice --batch-size")
    ap.add_argument("--accumulate-steps", type=int, default=1, help="optimizer step every N batches")
    ap.add_argument("--learning-rate", type=float, default=1e-4, help="trunk learning rate")
    ap.add_argument("--head-learning-rate", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--scheduler", choices=["none", "cosine"], default="none")
    ap.add_argument("--freeze-trunk-epochs", type=int, default=0, help="train the head alone for this many epochs first")
    ap.add_argument("--update-bn-stats", action="store_true", help="let BatchNorm re-estimate running statistics")
    ap.add_argument("--fp32", action="store_true", help="disable bfloat16 autocast")
    ap.add_argument("--select-by", choices=["mae", "pearson"], default="mae")
    ap.add_argument("--skip-zero-shot", action="store_true", help="skip the pre-training validation pass")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--max-sites-per-split", type=int, help="randomly cap each split for a smoke test")
    ap.add_argument("--no-progress", action="store_true")
    ap.add_argument("--out", default=None, help="model checkpoint path")
    args = ap.parse_args()

    if args.epochs <= 0:
        ap.error("--epochs must be positive")
    if args.accumulate_steps < 1:
        ap.error("--accumulate-steps must be at least one")
    if args.freeze_trunk_epochs < 0 or args.freeze_trunk_epochs > args.epochs:
        ap.error("--freeze-trunk-epochs must be between 0 and --epochs")
    if args.max_sites_per_split is not None and args.max_sites_per_split <= 0:
        ap.error("--max-sites-per-split must be positive")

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
    pin_memory = device.type == "cuda"
    validation_batch_size = args.validation_batch_size or args.batch_size * 2
    train_loader = make_loader(
        args.sequences, rows["train"], targets, args.batch_size, True, args.num_workers, pin_memory
    )
    validation_loader = make_loader(
        args.sequences, rows["validation"], targets, validation_batch_size, False, args.num_workers, pin_memory
    )
    test_loader = make_loader(
        args.sequences, rows["test"], targets, validation_batch_size, False, args.num_workers, pin_memory
    )

    model = PangolinUsage(args.tissue, args.fold, args.weights_dir).to(device)
    head_parameters = list(model.head.parameters())
    head_ids = {id(parameter) for parameter in head_parameters}
    trunk_parameters = [parameter for parameter in model.parameters() if id(parameter) not in head_ids]
    optimizer = torch.optim.Adam(
        [
            {"params": trunk_parameters, "lr": args.learning_rate},
            {"params": head_parameters, "lr": args.head_learning_rate},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        if args.scheduler == "cosine"
        else None
    )
    autocast_enabled = not args.fp32 and device.type in {"cuda", "cpu"}
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"device={device} tissue={args.tissue} fold={args.fold} model_number={model.model_number} "
        f"receptive_field={model.receptive_field:,} bp parameters={parameter_count:,} "
        f"bf16={autocast_enabled} "
        f"sites(train/validation/test)={len(rows['train']):,}/{len(rows['validation']):,}/{len(rows['test']):,}",
        flush=True,
    )

    def autocast():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast_enabled)

    zero_shot = None
    if not args.skip_zero_shot:
        actual, predicted = predict_loader(model, validation_loader, device, autocast_enabled)
        zero_shot = metric_bundle(actual, predicted)
        print(
            f"zero-shot validation: mae={zero_shot['all']['mae']:.5f} "
            f"pearson={zero_shot['all']['pearson']:.4f}",
            flush=True,
        )

    total_batches = args.epochs * (len(train_loader) + len(validation_loader))
    progress = None if args.no_progress else tqdm(
        total=total_batches, desc="train + validation", unit="batch", dynamic_ncols=True
    )
    best_validation = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch: int | None = None
    history: list[dict] = []
    started = time.monotonic()
    try:
        for epoch in range(1, args.epochs + 1):
            frozen_trunk = epoch <= args.freeze_trunk_epochs
            model.freeze_trunk(frozen_trunk)
            model.train()
            if not args.update_bn_stats:
                model.eval_batch_norm()
            loss_sum = 0.0
            examples = 0
            optimizer.zero_grad(set_to_none=True)
            for step, (codes, target) in enumerate(train_loader, start=1):
                codes = codes.to(device, non_blocking=pin_memory)
                target = target.to(device, non_blocking=pin_memory)
                with autocast():
                    logits = model(codes_to_one_hot(codes))
                loss = usage_loss(logits.float(), target)
                (loss / args.accumulate_steps).backward()
                if step % args.accumulate_steps == 0 or step == len(train_loader):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                loss_sum += float(loss.item()) * len(target)
                examples += len(target)
                if progress is not None:
                    progress.update(1)
                    progress.set_postfix(epoch=f"{epoch}/{args.epochs}", loss=f"{loss_sum / examples:.4f}")

            validation_actual, validation_prediction = predict_loader(
                model, validation_loader, device, autocast_enabled, progress=progress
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
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": loss_sum / examples,
                    "trunk_frozen": frozen_trunk,
                    "validation": validation,
                }
            )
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
    output = Path(
        args.out or f"results/pangolin_finetuned_{args.tissue}_fold{args.fold}_{args.target}.pt"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": best_state,
            "tissue": args.tissue,
            "fold": args.fold,
            "model_number": model.model_number,
            "input_length": INPUT_LENGTH,
            "target": args.target,
            "seed": args.seed,
            "best_epoch": best_epoch,
            "receptive_field": model.receptive_field,
        },
        output,
    )

    test_progress = None if args.no_progress else tqdm(
        total=len(test_loader), desc="test evaluation", unit="batch", dynamic_ncols=True
    )
    try:
        test_actual, test_prediction = predict_loader(
            model, test_loader, device, autocast_enabled, progress=test_progress
        )
    finally:
        if test_progress is not None:
            test_progress.close()
    # Per-site predictions from the best checkpoint, for downstream analyses that
    # need to compare models site by site rather than only in aggregate.
    best_validation_actual, best_validation_prediction = predict_loader(
        model, validation_loader, device, autocast_enabled
    )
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

    summary = {
        "model": "pangolin_finetuned",
        "tissue": args.tissue,
        "fold": args.fold,
        "model_number": model.model_number,
        "input_length": INPUT_LENGTH,
        "receptive_field": model.receptive_field,
        "parameters": parameter_count,
        "target": args.target,
        "device": str(device),
        "bf16": autocast_enabled,
        "batch_size": args.batch_size,
        "validation_batch_size": validation_batch_size,
        "accumulate_steps": args.accumulate_steps,
        "learning_rate": args.learning_rate,
        "head_learning_rate": args.head_learning_rate,
        "weight_decay": args.weight_decay,
        "scheduler": args.scheduler,
        "freeze_trunk_epochs": args.freeze_trunk_epochs,
        "update_bn_stats": args.update_bn_stats,
        "select_by": args.select_by,
        "seed": args.seed,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "elapsed_seconds": time.monotonic() - started,
        "n_train": len(rows["train"]),
        "n_validation": len(rows["validation"]),
        "n_test": len(rows["test"]),
        "zero_shot_validation": zero_shot,
        "validation": history[best_epoch - 1]["validation"],
        "test": metric_bundle(test_actual, test_prediction),
        "history": history,
        "checkpoint": str(output),
        "predictions": str(predictions_path),
    }
    summary_path = output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "history"}, indent=2))
    print(f"summary -> {summary_path}")


if __name__ == "__main__":
    main()
