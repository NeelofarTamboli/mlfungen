# CNN architecture improvements

Proposed and implemented changes to the version-two acceptor-usage CNN, with
the measurements that motivated each one. Nothing here has been trained yet;
the numbers below are from the existing runs in `results/`.

## Where the current models stand

Test set, `mean` target, genome-wide training chromosomes:

| model | parameters | Pearson (all) | Pearson (alt 0.1–0.9) |
| --- | --- | --- | --- |
| `80bp` dilated | 20,545 | 0.333 | 0.209 |
| `400bp` dilated | 26,881 | 0.391 | 0.268 |
| `400bp` local_global | 107,937 | 0.410 | 0.269 |
| `2000bp` dilated | 33,217 | 0.410 | 0.276 |
| `2000bp` local_global | 114,273 | 0.419 | 0.280 |
| `10000bp` dilated | 42,721 | 0.421 | 0.280 |
| `10000bp` dilated, visible 2000 bp | 42,721 | **0.444** | **0.295** |
| SpliceAI (pretrained, chr1/chr3 only) | ~700,000 | 0.558 | 0.348 |

## How much headroom exists

The two replicates give an upper bound on any model's achievable correlation.
Using Spearman–Brown to get the reliability of the two-replicate mean, and
taking its square root as the ceiling on Pearson against that mean:

| subset | r(rep1, rep2) | reliability of mean | ceiling on Pearson |
| --- | --- | --- | --- |
| test, all (n=42,738) | 0.898 | 0.947 | **0.973** |
| test, alternative 0.1–0.9 (n=20,693) | 0.649 | 0.787 | **0.887** |

Broken down by minimum read support across replicates (test set):

| min support | n | r(rep1, rep2) | ceiling |
| --- | --- | --- | --- |
| [0, 1) | 292 | 0.855 | 0.960 |
| [1, 5) | 6,158 | 0.782 | 0.937 |
| [5, 20) | 5,745 | 0.875 | 0.966 |
| [20, 100) | 12,575 | 0.897 | 0.973 |
| [100, ∞) | 17,968 | 0.927 | 0.981 |

**Label noise is not the binding constraint.** The best model reaches 0.444
against a ceiling of 0.973. Only 15% of test sites (18% of alternative sites)
have minimum support below 5, and even that bin has a ceiling of 0.72–0.94.
Capacity and training are the limiting factors, so architecture work is where
the gain is.

## Tier 1 — depth per dilation stage

`dilation_schedule` currently emits **one** residual block per dilation level,
and `ResidualDilatedBlock` holds **one** width-3 convolution. The 10 kb model
is therefore ~13 convolutions deep at 32 channels (42,721 parameters).
SpliceAI-10k uses 4 residual units per dilation stage with 2 convolutions per
unit — roughly 32 convolutions and ~700k parameters — and scores 0.558 against
this model's 0.421. The current model is close to a 1-unit ablation of it.

**Change:** `units_per_stage` (default 4) residual units at each dilation, each
holding `convs_per_unit` (default 2) convolutions. Combined with `--channels 64`
this is the largest single structural change available.

## Tier 2 — what the head discards

### Multi-scale fusion

`DilatedResidualCNN.forward` reads `logits[:, L // 2]` from the **final** layer
only. The width-11 stem (which sees the AG dinucleotide and the polypyrimidine
tract) and the early dilation stages (which see the branch point, 20–50 nt
upstream) reach the head only through whatever survives the residual stream.

**Change:** collect the centre column after the stem and after every dilation
stage, concatenate, apply LayerNorm, and use a linear head. The existing
`local_global` architecture is a two-point special case of this idea and was
worth +0.019 Pearson at 400 bp; generalising it across every scale is the
natural extension.

### Relative position channels

Convolutions are translation-equivariant, but this task is not translation
invariant — the branch point, polypyrimidine tract and AG sit at characteristic
distances from the junction. Position currently enters the model *only* through
the final centre slice.

**Change:** `positional_channels` extra input channels encoding signed distance
from the junction (normalised distance, then sine/cosine pairs at geometric
frequencies), concatenated to the one-hot input.

### GroupNorm instead of BatchNorm

At 10 kb the auto batch size is 16, so BatchNorm estimates its statistics from
16 examples and train/eval behaviour diverges. This also makes long-context
runs not directly comparable to short-context ones, which use batch 128.

**Change:** `norm="group"` (default for the new architecture) using
`nn.GroupNorm`, which is batch-size independent.

## Tier 3 — cheap corrections

- **Dilation overshoot.** At 10 kb the schedule runs to dilation 4096 for a
  16,393 bp receptive field on a 10,000 bp input: the outer blocks convolve
  mostly over zero padding. `cap_receptive_field` clamps the final dilation to
  the smallest value that still covers the context (10 kb becomes
  `1, 2, …, 2048, 900`, receptive field 10,001, same depth).
- **Channel dropout.** `nn.Dropout1d` drops whole feature maps, which is the
  appropriate regulariser for convolutions; the current code drops individual
  elements.
- **Separable convolutions.** `separable=True` replaces each dilated
  convolution with a depthwise + pointwise pair, buying roughly 3–4× the depth
  for the same cost at long context.
- **Visible-context sweep.** The single best result so far (0.421 → 0.444) came
  from masking the 10 kb input down to 2 kb visible. Only one value has been
  tried; 1 kb / 3 kb / 5 kb is the cheapest experiment available. Masking is
  supported by the new architecture too.

## Training changes (not architecture, but likely larger)

From the 2 kb history, validation Pearson was still climbing at epoch 20
(0.4085, versus 0.4047 at the selected epoch 14) and training loss was falling
monotonically. **The models are undertrained**, and checkpoints are selected on
validation MAE while results are reported as Pearson — so a non-optimal epoch
is being reported.

- `--epochs 60` with `--scheduler cosine`.
- `--select-by pearson` to make checkpoint selection match the reported metric.

## Deliberately not prioritised

**Support-weighted loss.** Only 15% of test sites have minimum support below 5,
and the ceiling in that bin is still 0.72. Worth doing eventually, but it is a
second-order correction, not the gap.

## Suggested first experiment

```bash
python -m models.train_cnn_v2 --context 2000 --target mean --architecture deep \
    --channels 64 --units-per-stage 4 --convs-per-unit 2 \
    --positional-channels 5 --epochs 60 --scheduler cosine --select-by pearson
```

706,817 parameters (57 convolutions, receptive field 2,011) against the current
2 kb model's 33,217 and 12 — and almost exactly SpliceAI's parameter count.
Well inside the L4's 23 GB. This is the cleanest test
of whether capacity explains the gap to SpliceAI. If it does, repeat at 10 kb
with `--visible-context 2000`, which is the best input framing found so far.
