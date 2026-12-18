# Predicting quantitative acceptor splice-site usage in K562 from genomic sequence

**COMS W4762 final report — 18 December 2026**
Neelofar Farukh Tamboli (labels, QC, pretrained baselines) · Zala Bhan (sequence extraction, splits,
local baselines, long-context CNN runs) · Anh Nguyen (CNN architectures, context sweep, fine-tuning)

Repository: `NeelofarTamboli/mlfungen`. Every number below is traceable to a committed result file;
`results/final_experiment_summary.md` lists the file and commit for each, and
`results/final_comparison_table.tsv` is the machine-readable version of Tables 1 and 2.

---

## Abstract

We asked whether genomic sequence alone can predict *how much* an internal acceptor splice site is
used in K562, rather than whether it is a splice site at all. Using McSplicer on two replicates of
ENCODE K562 poly(A)+ RNA-seq, we built quantitative acceptor-usage labels for 148,422 sites and held
out chromosomes 1, 3, 5, 7 and 9 — the chromosomes SpliceAI and Pangolin also held out — for testing.
Local sequence features reach Pearson 0.31 on held-out chromosomes. Convolutional networks trained
from scratch improve steadily with context width up to about 2 kb (Pearson 0.45) and not beyond.
Pretrained models, with no exposure to our labels, do better still: SpliceAI 0.56 and Pangolin 0.60
on the chr1+chr3 subset. Fine-tuning Pangolin's brain usage head on our training chromosomes for five
epochs gives the best result in the project, Pearson 0.65 and R² 0.43. Every model is substantially
weaker on sites of intermediate usage (0.1–0.9), where the labels are also least reproducible
(replicate r = 0.65 versus 0.90 overall). The practical conclusion is that for this task transfer
from a large pretrained splicing model is worth far more than architecture search at our scale, and
that intermediate-usage sites remain largely unexplained.

---

## 1. Introduction and framing

Splice-site prediction is usually posed as classification: is this position a splice site? SpliceAI
(Jaganathan et al. 2019) answers that question from 10 kb of flanking sequence. The quantitative
question — given that a site is used, *what fraction of transcripts use it* — is harder and more
biologically informative, because it is where alternative splicing lives.

Our professor's feedback shaped the project in three ways, and we address each explicitly:

1. **Pangolin is prior art.** Pangolin (Zeng & Li 2022) already predicts quantitative splice-site
   usage from sequence with a dilated CNN. Predicting usage rather than presence is therefore not
   novel on its own. We treat Pangolin as a baseline to beat and as a starting point to fine-tune
   from, and we report both.
2. **Match SpliceAI's context sweep.** We use SpliceAI's own window sizes — 80, 400, 2,000 and
   10,000 nt — so our numbers line up with the published comparison directly.
3. **Use SpliceAI's and Pangolin's test chromosomes.** We hold out chromosomes 1, 3, 5, 7 and 9, so
   the pretrained baselines are not evaluated on sequence they were trained on.

The question this report answers is: **how much of the variation in acceptor usage in K562 is
predictable from sequence, and how much sequence context does that take?**

---

## 2. Data and methods

### 2.1 RNA-seq and usage labels

ENCODE experiment ENCSR000AEO, K562 poly(A)+ RNA-seq, two isogenic replicates
(BAMs `ENCFF864OUS` and `ENCFF696CSX`), aligned by ENCODE to GRCh38 (no-alt analysis set) against
GENCODE v29. We used ENCODE's processed BAMs rather than re-aligning from SRA, as advised. The
library is reverse-stranded, and reads were split by transcript strand before signal counting.

Labels come from McSplicer (Alqassem et al. 2021, `canzarlab/McSplicer` at commit `d6a22c3`), run
per replicate. McSplicer estimates, for each splice site, the fraction of transcripts in which it is
used — exactly the quantity we want to predict. We model **internal acceptor sites only**: McSplicer's
donor values in this dataset are close to binary and carry little quantitative signal, so a
regression target built from them would be uninformative. This narrows the professor's "report donors
and acceptors separately" to acceptors alone, and we flag it as a limitation rather than a result.

A site's locus is the first exonic base. Windows are cut around the junction index (L−1 on the plus
strand, L on the minus strand) and reverse-complemented on the minus strand, so position W/2 of every
oriented window is the first exonic base regardless of strand.

### 2.2 Quality control and the prediction target

After McSplicer, sites were kept only if they were matched in both replicates, carried non-zero read
support in both, and were not flagged as also being a transcript start (where "acceptor usage" is not
well defined). The genome-wide table `results/person_b_acceptors_all.tsv` holds the **148,422 sites**
that pass; we verified that every row in it carries `in_primary_qc = True` and
`also_transcript_start = False`. Encoding QC (`results/sequence_qc_all.json`) shows 99.29 % of windows
carry a canonical AG dinucleotide at the locus, identical across strands (99.28 % plus, 99.30 % minus),
no site needed chromosome-end padding, and 50 sites contain a non-ACGT base within 10 kb.

The **prediction target is the mean of the two replicates**, `(usage_rep1 + usage_rep2) / 2`. Target
distribution over all 148,422 sites: mean 0.696, median 0.837; 30.4 % of sites at or above 0.95,
7.8 % at or below 0.05, and 48.4 % in the **alternative band 0.1–0.9**. Because usage piles up near 1,
we report every metric twice: over all sites, and over the alternative subset alone — the professor's
point that near-constitutive sites inflate correlations.

### 2.3 Splits

Splits are assigned by chromosome only (`src/make_splits.py`), test first, then validation, remainder
train:

| Split | Chromosomes | Sites |
|---|---|---|
| Train | chr6, chr8, chr10–chr22, chrX, chrY | **89,776** |
| Validation | chr2, chr4 | **15,908** |
| Test | chr1, chr3, chr5, chr7, chr9 | **42,738** (20,693 alternative) |

The test set contains chr1 14,844, chr3 8,630, chr5 6,320, chr7 7,072 and chr9 5,872 sites. The
**chr1+chr3 subset is 23,474 sites (11,344 alternative)** and is the set on which SpliceAI and
zero-shot Pangolin were scored, so it is the only set on which every model family can be compared.

An earlier, smaller regime (train chr2 = 10,872; validation chr4 = 5,036; test chr1+chr3 = 23,474) was
used for the November baselines; §3.2 reconciles the two.

### 2.4 Local baselines

Three references, all trained on the genome-wide training chromosomes and selected on chr2+chr4:

- **Training mean** — predicts the training target mean (0.6900) for every site. Its R² is ≈ 0 by
  construction and its MAE is the number any usable model must beat.
- **Ridge regression** (α selected from {0.01, 0.1, 1, 10, 100} by validation MAE; 100 chosen).
- **Gradient boosting** (`HistGradientBoostingRegressor`, 200 iterations, learning rate 0.05,
  15 leaves, L2 1.0).

Both regressors use 83 features from an oriented 100 bp window: the MaxEntScan acceptor 23-mer score
(`maxentpy`), GC fraction, and normalised 2-mer and 3-mer counts.

### 2.5 CNN architectures

All models are 1-D CNNs over a one-hot window (N → all-zero) centred on the first exonic base,
emitting one logit at the centre position, trained with **binary cross-entropy on the 0–1 usage
target** (`F.binary_cross_entropy_with_logits`) rather than squared error, following SpliceAI and
Pangolin. Adam, learning rate 1e-3. Three architecture families, all at **32 channels, kernel 11**:

| Family | Structure | Parameters (10 kb) |
|---|---|---|
| `dilated` | width-11 stem, one residual block per power-of-two dilation | 42,721 |
| `local_global` | `dilated` plus a separate local branch fused at the head | 123,777 |
| `deep` | `units_per_stage` residual units per dilation, 2 convolutions each, GroupNorm, multi-scale head reading the centre column after the stem and after every stage, 5 positional channels encoding signed distance from the junction | 143,745 |

The `deep` runs used `units_per_stage = 2`. The architecture proposal
(`docs/cnn_architecture_improvements.md`) specified 4 units per stage at 64 channels; what was run is
roughly half of that design in both dimensions.

### 2.6 Context masking — retrained, not masked at inference

To separate *how much sequence a model can see* from *how much capacity it has*, masked models replace
the flanking columns of the input with all-zero one-hot vectors, preserving the junction index, the
input length, the architecture and the parameter count exactly.

**This masking is applied during training, not at inference.** `--visible-context` is a training
argument; the mask lives inside `forward()`, is stored in the checkpoint's model config, and is
re-applied whenever the checkpoint is loaded. Each masked model in this report is therefore a
**separate model retrained from scratch with its flanks hidden**, with its own 20- or 30-epoch
training history, its own elapsed wall-clock time and its own checkpoint. We did **not** run the other
experiment — taking a full-context model and hiding its flanks only at evaluation time — and no result
here should be read as that.

### 2.7 Pretrained baselines

**SpliceAI** 1.3.1, the five published Keras models, averaged, acceptor output channel. Its output is
the probability that a position is an acceptor — not a usage value — so only Pearson and Spearman are
meaningful for it; R² and MAE would mostly measure the scale mismatch and are not reported.

**Pangolin** (`tkzeng/Pangolin` at `5cf94b8`), published weights, the four tissue usage heads (heart,
liver, brain, testis; model numbers 1, 3, 5, 7), each averaged over the three published weight files,
plus the mean of the four tissues. Pangolin's usage outputs are on the same 0–1 scale as our target,
so all four metrics apply. None of its tissues is K562, so this is a cross-tissue comparison.

Both models use ±5,000 bp and were scored on chr1+chr3 only, for compute reasons. We verified the
coordinate convention by scoring offsets −2…+2 around each locus: every output peaks at offset 0
(`results/pretrained_offsets_pangolin_test_chr1_chr3.tsv`); the four Pangolin usage heads average
0.728–0.752 at the locus and at most 0.0006 at the neighbouring offsets, and SpliceAI averages 0.816
versus at most 0.004. Inference ran in bfloat16 on CPU.

### 2.8 Fine-tuning Pangolin

We fine-tuned Pangolin's **brain usage head** (model number 5; 696,673 parameters; 10,001 bp input) on
our training chromosomes: 5 epochs, trunk frozen for the first epoch (the head alone trains, as a
linear probe), learning rate 1e-4 for the trunk and 1e-3 for the head, batch size 16, bfloat16,
BatchNorm kept in eval mode so the pretrained running statistics survive. The checkpoint was selected
by **validation MAE** on chr2+chr4; the best epoch was 4 of 5 in all three runs.

**The three runs are not cross-validation folds.** Pangolin ships three independently trained weight
files per output head (`final.{1,2,3}.5.3.v2`), and the published baseline averages all three. We
fine-tuned each of the three separately, so our three runs are **three different pretrained
initialisations trained on one identical chromosome split**, and "mean of 3" is an ensemble of those
three, matching how the published zero-shot baseline is scored. No data partition differs between
them. Training, validation and test sizes are **identical across all three runs: n_train = 89,776,
n_validation = 15,908, n_test = 42,738** — the same genome-wide split as every CNN.

### 2.9 Metrics

All metrics come from `analysis.evaluate.evaluate_predictions`: Pearson, Spearman, R² and MAE, after
dropping non-finite pairs, over two subsets — all test sites, and the alternative subset
`0.1 ≤ target ≤ 0.9` inclusive. Validation and test metrics are reported separately throughout and
are never pooled.

### 2.10 Leakage verification

We checked that chr1 and chr3 — the chromosomes carrying our headline numbers — never entered training
or fine-tuning, three ways:

1. **By construction.** `src/make_splits.py` assigns the split from the chromosome alone; chr1 and chr3
   are test chromosomes in both split files. Both `models/train_cnn_v2.py` and
   `models/finetune_pangolin.py` select rows by that `split` column only.
2. **Empirically.** Each committed fine-tuned prediction file contains 42,738 test rows (chr1, chr3,
   chr5, chr7, chr9) and 15,908 validation rows (chr2, chr4). **Zero chr1 or chr3 rows appear outside
   the test split in any of the three.**
3. **By reproduction.** Recomputing the test metrics from those prediction files reproduces the
   authors' reported values exactly (initialisation 1: Pearson 0.6350, Spearman 0.4879, R² 0.3984,
   MAE 0.1862), confirming the predictions and the reported metrics describe the same rows.

One caveat belongs beside every fine-tuned number. SpliceAI and Pangolin held out chromosomes 1, 3, 5,
7 and 9 in their original training, which is why we adopted them as our test set — but **our training
chromosomes (chr6, chr8, chr10–22, chrX) and our validation chromosomes (chr2, chr4) were in their
training data.** The fine-tuned model's *validation* numbers are therefore optimistic, and the epoch
we selected was selected on data the pretrained trunk had already seen. Its *test* numbers are clean.

---

## 3. Results

### 3.1 The labels are reproducible, and least so where it matters most

Replicate agreement on the held-out test chromosomes is Pearson 0.898 and Spearman 0.886 over 42,738
sites (**Figure 1a**). Agreement rises monotonically with read support, from r = 0.782 in the 1–5 read
bin to r = 0.927 above 100 reads (**Figure 1b, 1c**).

Following `docs/cnn_architecture_improvements.md` we convert agreement into a ceiling on achievable
Pearson against the replicate mean, using the Spearman–Brown formula: reliability = 2r/(1+r), ceiling
= √reliability. On all test sites this gives 0.898 → 0.947 → **ceiling 0.973**; on the alternative
subset, 0.649 → 0.787 → **ceiling 0.887**. We reproduce these numbers exactly.

Two readings matter. First, label noise is not what limits us on all sites: our best model reaches
0.65 against a ceiling of 0.97. Second, the ceiling drops sharply on alternative sites, and the
replicate correlation there is only 0.649 — intermediate-usage sites are genuinely harder to *measure*,
not only to predict. The ceiling itself assumes replicate disagreement is independent noise; shared
biases (one annotation, one EM model, one library protocol) are invisible to it, so the true
achievable correlation is somewhat lower than 0.97.

### 3.2 Local baselines, and which baseline fit to use

The local-feature baselines were fitted twice. The November fit trained on chr2 alone (10,872 sites);
the December refit trained on all genome-wide training chromosomes (89,776 sites). **Both are scored
on exactly the same 23,474 chr1+chr3 test rows with the same target**, so the difference is the
baseline's own training data, nothing else:

| Model | chr2-only fit (10,872 train) | Genome-wide fit (89,776 train) |
|---|---|---|
| Ridge | 0.2519 | **0.2619** |
| Gradient boosting | 0.2857 | **0.3162** |

**The final comparison in this report uses the genome-wide refit throughout.** Using the weaker
chr2-only fit alongside pretrained models would overstate the pretrained advantage by about 0.03
Pearson. The superseded fit is retained in `results/final_comparison_table.tsv` with
`trained_on = "chr2 only (superseded)"` and excluded from the headline tables.

Gradient boosting at Pearson 0.3107 (genome-wide test) is the number to beat: local sequence around
the acceptor explains a real but modest part of usage.

### 3.3 Context helps, up to about 2 kb

**Figure 2** shows test Pearson against input width for all three architecture families. For the
`deep` family: 80 bp 0.3369 → 400 bp 0.4184 → 2 kb **0.4470** → 10 kb 0.4357.

The gain is front-loaded. Widening 80 → 400 bp is worth +0.082 Pearson, the largest single step in the
project: 80 bp covers the AG dinucleotide and most of the polypyrimidine tract, while 400 bp reaches
the branch point and the adjacent exon. Widening 400 bp → 2 kb adds a further +0.029. Widening
2 kb → 10 kb adds nothing (−0.011). The same ordering holds on the chr1+chr3 subset (0.4544 vs 0.4459)
and in validation (0.4342 vs 0.4171), so it is not a test-set artefact.

**Why the 2 kb and 10 kb models did not train for the same number of epochs.** The 2 kb `deep` model
ran 60 epochs (best at 30) and the 10 kb `deep` model 30 epochs (best at 19). The budgets differ
because cost per epoch does: one 10 kb epoch takes roughly eleven times as long as a 2 kb epoch
(7.4 h total for 30 epochs versus 1.3 h for 60), and the 10 kb runs were scheduled against a fixed
wall-clock budget shared with the masking sweep. The two runs also differ in size — 143,745 parameters
at 10 kb versus 105,441 at 2 kb — because the dilation schedule grows with the input. So the honest
statement is **"10 kb did not beat 2 kb at this capacity and this training budget"**, not "distal
sequence is uninformative". Two observations keep the claim from being vacuous: the 10 kb model
reached its best validation score at epoch 19 of 30 and then stopped improving, so it was not
obviously cut short; and SpliceAI, with roughly 700,000 parameters over the same 10 kb, reaches 0.558
zero-shot, which suggests the limit is our capacity and budget rather than the information content of
the window.

### 3.4 Masking distal context: the two architectures disagree

**Figure 3** compares each masked model with its unmasked control. Every bar is a separate model
retrained with its flanks hidden (§2.6).

| Architecture | Full | Visible 2 kb | Visible 400 bp | Visible 80 bp |
|---|---|---|---|---|
| `deep`, 10 kb input | **0.4357** | 0.3969 | 0.4300 | — |
| `dilated`, 10 kb input | 0.4212 | **0.4439** | — | — |
| `dilated`, 400 bp input | **0.3912** | — | — | 0.3299 |

The cleanest result is the last row: restricting a 400 bp `dilated` model to 80 bp of visible sequence
costs 0.061 Pearson and lands it at 0.3299, almost exactly the 80 bp model's own 0.3330. Window width,
not parameter count, is what the context experiments vary — the masked model has a 400 bp model's
capacity and an 80 bp model's performance.

The 10 kb rows conflict. Hiding the flanks hurts the `deep` model but *helps* the `dilated` model by
+0.023. We cannot resolve this with what we have, and we do not claim to: the two 10 kb `dilated` runs
came from an earlier version of the training code, ran 20 epochs on `mps` rather than 30 on `cuda`,
and **both reported their best epoch as epoch 20 of 20** — they had not converged when they stopped.
A 0.02 Pearson difference under those conditions is not attributable to masking.

Anh's 10 kb sweep (`deep`, identical 143,745 parameters, identical 30-epoch budget, one seed, three
visible widths) is the best-controlled context experiment we have, and within it the ordering is
non-monotonic: full 0.4357, visible 400 bp 0.4300, visible 2 kb 0.3969. A model that sees *less*
(400 bp) outscoring one that sees *more* (2 kb) has no mechanistic explanation; with one seed per
setting we cannot separate it from run-to-run variance, and the visible-400 bp run peaked at epoch 29
of 30, so it may also have been still improving.

### 3.5 Pretrained models beat everything we trained from scratch

**Table 1** and **Figure 4** put every model family on the same 23,474 chr1+chr3 rows.

### Table 1 — held-out chr1 + chr3 (23,474 sites; 11,344 alternative)

| Model | Trained on | Score | Pearson | Spearman | R² | MAE | Pearson (alt) | R² (alt) | MAE (alt) |
|---|---|---|---|---|---|---|---|---|---|
| **Pangolin brain fine-tuned, mean of 3 inits** | pretrained + fine-tuned | usage | **0.6541** | **0.5128** | **0.4252** | 0.1846 | **0.4496** | **−0.1540** | **0.1835** |
| Pangolin brain fine-tuned, init 3 | pretrained + fine-tuned | usage | 0.6444 | 0.5079 | 0.4105 | 0.1861 | 0.4361 | −0.1903 | 0.1870 |
| Pangolin brain fine-tuned, init 2 | pretrained + fine-tuned | usage | 0.6414 | 0.5043 | 0.4056 | 0.1858 | 0.4435 | −0.1937 | 0.1868 |
| Pangolin brain fine-tuned, init 1 | pretrained + fine-tuned | usage | 0.6351 | 0.4838 | 0.3975 | 0.1874 | 0.4291 | −0.2136 | 0.1879 |
| Pangolin mean of 4 tissues (zero-shot) | pretrained only | usage | 0.6014 | 0.4420 | 0.2234 | 0.1927 | 0.3866 | −0.9854 | 0.2552 |
| Pangolin brain (zero-shot) | pretrained only | usage | 0.5985 | 0.4361 | 0.1941 | 0.1949 | 0.3857 | −1.0862 | 0.2646 |
| Pangolin testis (zero-shot) | pretrained only | usage | 0.5981 | 0.4376 | 0.2314 | **0.1929** | 0.3849 | −0.9395 | 0.2509 |
| Pangolin heart (zero-shot) | pretrained only | usage | 0.5952 | 0.4347 | 0.1835 | 0.1953 | 0.3812 | −1.1259 | 0.2676 |
| Pangolin liver (zero-shot) | pretrained only | usage | 0.5935 | 0.4303 | 0.2182 | 0.1953 | 0.3781 | −0.9406 | 0.2499 |
| SpliceAI (zero-shot) | pretrained only | splice-site probability | 0.5579 | 0.3957 | – | – | 0.3480 | – | – |
| CNN 2 kb deep | our labels, genome-wide | usage | 0.4544 | 0.3572 | 0.1828 | 0.2222 | 0.2947 | −0.4030 | 0.2044 |
| CNN 10 kb deep | our labels, genome-wide | usage | 0.4459 | 0.3565 | 0.1819 | 0.2248 | 0.2926 | −0.3503 | 0.2007 |
| CNN 10 kb deep, visible 400 bp | our labels, genome-wide | usage | 0.4402 | 0.3339 | 0.1832 | 0.2294 | 0.2784 | −0.3145 | 0.1983 |
| CNN 2 kb local_global | our labels, genome-wide | usage | 0.4279 | 0.3301 | 0.1720 | 0.2303 | 0.2870 | −0.3056 | 0.1982 |
| CNN 400 bp deep | our labels, genome-wide | usage | 0.4230 | 0.3138 | 0.1514 | 0.2282 | 0.2706 | −0.4314 | 0.2059 |
| CNN 10 kb local_global | our labels, genome-wide | usage | 0.4217 | 0.3164 | 0.1630 | 0.2302 | 0.2837 | −0.3257 | 0.1991 |
| CNN 400 bp local_global | our labels, genome-wide | usage | 0.4216 | 0.3161 | 0.1586 | 0.2304 | 0.2753 | −0.3690 | 0.2030 |
| CNN 10 kb deep, visible 2 kb | our labels, genome-wide | usage | 0.4048 | 0.3132 | 0.1532 | 0.2337 | 0.2707 | −0.2981 | 0.1956 |
| CNN 400 bp dilated | our labels, genome-wide | usage | 0.4002 | 0.2998 | 0.1521 | 0.2360 | 0.2672 | −0.2824 | 0.1967 |
| CNN 80 bp deep | our labels, genome-wide | usage | 0.3465 | 0.2333 | 0.1178 | 0.2466 | 0.2288 | −0.2249 | 0.1928 |
| CNN 80 bp dilated | our labels, genome-wide | usage | 0.3424 | 0.2360 | 0.1113 | 0.2455 | 0.2201 | −0.2688 | 0.1960 |
| CNN 400 bp dilated, visible 80 bp | our labels, genome-wide | usage | 0.3387 | 0.2243 | 0.1041 | 0.2438 | 0.2147 | −0.3198 | 0.1988 |
| Gradient boosting, local features | our labels, genome-wide | usage | 0.3162 | 0.2181 | 0.0999 | 0.2552 | 0.2224 | −0.1411 | 0.1893 |
| Ridge, local features | our labels, genome-wide | usage | 0.2619 | 0.1793 | 0.0682 | 0.2607 | 0.1803 | −0.1648 | 0.1929 |
| Training mean | our labels, genome-wide | usage | – | – | −0.0007 | 0.2763 | – | −0.1252 | 0.1933 |

Zero-shot Pangolin (0.6014) and SpliceAI (0.5579), neither of which has ever seen a K562 label, both
beat our best from-scratch CNN (0.4544). The four Pangolin tissues fall within 0.008 Pearson of each
other and their mean is best by a small margin, so the choice of tissue barely matters for K562 —
consistent with these heads capturing general splicing grammar rather than tissue identity.

Zero-shot Pangolin ranks sites well but is **badly calibrated** on alternative sites: R² ≈ −1 and MAE
0.2552, worse than predicting the training mean (0.1933). It predicts about 0.75 on average where the
truth averages 0.61. Good ranking with bad calibration is exactly what you expect from a model trained
on other tissues and other species.

The zero-shot Pangolin scoring was produced twice independently — once in November
(branch `neelofar/pretrained-baselines`) and once in December by a different team member (`1f9d4fc`) —
and the two agree to within 0.0016 on every metric, the spread expected from bfloat16 inference.

### 3.6 Fine-tuning is the single biggest gain

Five epochs of fine-tuning on our training chromosomes takes the brain head from 0.5985 to 0.6541
Pearson on chr1+chr3 (**Figure 5a**), and from R² 0.1941 to **0.4252** (**Figure 5b**). On the
alternative subset the calibration repair is larger than the ranking gain: R² moves from −1.0862 to
−0.1540 and MAE from 0.2646 to 0.1835 (**Figure 5c**). Fine-tuning mostly teaches the model the K562
usage *scale*, which the cross-tissue zero-shot model could not know.

Spread across the three pretrained initialisations is small — 0.6351, 0.6414, 0.6444 — a range of
0.009 Pearson. Averaging them adds +0.010 over the best single run. This 0.009 spread is our only
empirical estimate of run-to-run variation anywhere in the project, and we use it as a rule of thumb:
**differences below about 0.01 Pearson should not be called improvements.**

### Table 2 — all five held-out chromosomes (42,738 sites; 20,693 alternative)

SpliceAI and zero-shot Pangolin were never scored on these rows and do not appear.
**Table 2 must not be ranked against Table 1** — different test sets.

| Model | Trained on | Pearson | Spearman | R² | MAE | Pearson (alt) | R² (alt) | MAE (alt) |
|---|---|---|---|---|---|---|---|---|
| **Pangolin brain fine-tuned, mean of 3 inits** | pretrained + fine-tuned | **0.6531** | **0.5105** | **0.4248** | **0.1835** | **0.4542** | **−0.1316** | **0.1795** |
| Pangolin brain fine-tuned, init 3 | pretrained + fine-tuned | 0.6410 | 0.5019 | 0.4057 | 0.1855 | 0.4401 | −0.1764 | 0.1835 |
| Pangolin brain fine-tuned, init 2 | pretrained + fine-tuned | 0.6409 | 0.5017 | 0.4065 | 0.1847 | 0.4461 | −0.1748 | 0.1831 |
| Pangolin brain fine-tuned, init 1 | pretrained + fine-tuned | 0.6350 | 0.4879 | 0.3984 | 0.1862 | 0.4350 | −0.1860 | 0.1834 |
| CNN 2 kb deep | our labels, genome-wide | 0.4470 | 0.3479 | 0.1779 | 0.2204 | 0.3015 | −0.3815 | 0.1997 |
| CNN 10 kb dilated, visible 2 kb | our labels, genome-wide | 0.4439 | 0.3460 | 0.1816 | 0.2229 | 0.2954 | −0.3440 | 0.1972 |
| CNN 10 kb deep | our labels, genome-wide | 0.4357 | 0.3460 | 0.1734 | 0.2237 | 0.2903 | −0.3410 | 0.1971 |
| CNN 10 kb deep, visible 400 bp | our labels, genome-wide | 0.4300 | 0.3261 | 0.1733 | 0.2283 | 0.2792 | −0.3028 | 0.1945 |
| CNN 10 kb dilated | our labels, genome-wide | 0.4212 | 0.3331 | 0.1637 | 0.2281 | 0.2800 | −0.3067 | 0.1957 |
| CNN 2 kb local_global | our labels, genome-wide | 0.4187 | 0.3218 | 0.1651 | 0.2288 | 0.2804 | −0.2945 | 0.1942 |
| CNN 400 bp deep | our labels, genome-wide | 0.4184 | 0.3128 | 0.1476 | 0.2264 | 0.2712 | −0.4175 | 0.2021 |
| CNN 10 kb local_global | our labels, genome-wide | 0.4117 | 0.3091 | 0.1569 | 0.2284 | 0.2803 | −0.3107 | 0.1948 |
| CNN 2 kb dilated | our labels, genome-wide | 0.4104 | 0.3168 | 0.1600 | 0.2308 | 0.2756 | −0.2776 | 0.1935 |
| CNN 400 bp local_global | our labels, genome-wide | 0.4100 | 0.3050 | 0.1511 | 0.2286 | 0.2692 | −0.3576 | 0.1988 |
| CNN 10 kb deep, visible 2 kb | our labels, genome-wide | 0.3969 | 0.3061 | 0.1492 | 0.2319 | 0.2658 | −0.2834 | 0.1917 |
| CNN 400 bp dilated | our labels, genome-wide | 0.3912 | 0.2920 | 0.1449 | 0.2341 | 0.2679 | −0.2704 | 0.1927 |
| CNN 80 bp deep | our labels, genome-wide | 0.3369 | 0.2270 | 0.1114 | 0.2446 | 0.2198 | −0.2223 | 0.1899 |
| CNN 80 bp dilated | our labels, genome-wide | 0.3330 | 0.2270 | 0.1060 | 0.2433 | 0.2095 | −0.2677 | 0.1930 |
| CNN 400 bp dilated, visible 80 bp | our labels, genome-wide | 0.3299 | 0.2179 | 0.0991 | 0.2416 | 0.2067 | −0.3161 | 0.1957 |
| Gradient boosting, local features | our labels, genome-wide | 0.3107 | 0.2105 | 0.0963 | 0.2528 | 0.2117 | −0.1400 | 0.1865 |
| Ridge, local features | our labels, genome-wide | 0.2631 | 0.1823 | 0.0687 | 0.2578 | 0.1748 | −0.1569 | 0.1894 |
| Training mean | our labels, genome-wide | – | – | −0.0019 | 0.2733 | – | −0.1114 | 0.1891 |

### 3.7 Validation and test are reported separately

Across all 15 v2 CNN runs, test Pearson exceeds validation Pearson by between +0.001 and +0.021. The
direction is consistent in every single run, which points to a property of the two site sets — the
validation chromosomes chr2 and chr4 are slightly harder — rather than to any leakage into test. We
therefore never quote a validation number as a test number, and we do not read the gap as headroom.
Per-run validation and test figures are in `results/final_experiment_summary.md` (Table C).

### 3.8 Alternative sites remain the open problem

Every model is far weaker on sites of intermediate usage. The best alternative-site Pearson in the
project is 0.4496 against 0.6541 on all sites, and the best alternative-site R² is **−0.1540** — still
worse than predicting the subset mean. Part of this is measurement: replicate agreement on this subset
is r = 0.649 against 0.898 overall. Part of it is that the subset removes most of the target's
variance, so R² is judged against a much smaller denominator. We cannot currently separate the two,
and we flag the alternative-site column as the honest weak point of the whole project.

---

## 4. Limitations

1. **Single seed.** Every v2 CNN run used seed 17; the earlier runs record no seed. The professor asked
   for a few random seeds per window size to get error bars, and we did not deliver them. The only
   variability estimate we have is the 0.009 Pearson spread across three pretrained initialisations in
   §3.6, which is not the same quantity. Treat all CNN differences below ~0.01 Pearson as unresolved.
2. **Unequal training budgets.** Epoch budgets vary across runs (20, 30, 50 and 60), scaled roughly to
   cost per epoch rather than held fixed. §3.3 explains the 2 kb/10 kb case specifically. Architecture
   comparisons between `deep`, `dilated` and `local_global` are confounded by this, and additionally by
   code version: the 2 kb and 10 kb `dilated` runs predate a rewrite of `models/cnn_v2.py` and ran on
   different hardware (`mps` rather than `cuda`).
3. **Two 10 kb runs had not converged** — both `dilated` 10 kb runs report best epoch 20 of 20.
4. **Capacity was never varied in a result we can verify.** All committed runs use 32 channels; the
   proposed 64-channel, 4-units-per-stage configuration was specified but no such result file exists.
   See §5 for the one capacity result reported to us.
5. **Acceptors only.** McSplicer's donor values are near-binary in this dataset, so the professor's
   "donors and acceptors separately" is answered for acceptors alone.
6. **One cell line.** HepG2 was scoped out, so the question of whether context requirements differ
   between cell types — one of the two novel angles the professor identified — is untouched.
7. **No attribution analysis.** In-silico mutagenesis, Integrated Gradients and TF-MoDISco were planned
   (Phase 5) and not run. We can say *how much* context helps, not *which distal elements* carry the
   signal — the other novel angle.
8. **Fine-tuning selection is not clean.** The checkpoint was chosen by validation MAE on chr2+chr4,
   chromosomes the pretrained Pangolin trunk saw during its own training (§2.10).
9. **Pretrained baselines cover chr1+chr3 only**, for compute reasons, which is why two test sets exist.
10. **Replicate QC was computed on chr1–chr4**; the genome-wide agreement figures in §3.1 were
    recomputed for this report from the committed label table.
11. **Generalisation beyond held-out chromosomes of one cell line is untested.** Nothing here shows the
    fine-tuned model transfers to another cell type, tissue or assay.

---

## 5. A capacity result reported by a teammate, not independently verified

Zala reported in the group chat a 32-versus-64-channel comparison in which overall MAE rose from
0.2281 to 0.2316 and alternative-site MAE rose from 0.1957 to 0.2024 — i.e. **widening the network to
64 channels made it worse on both measures.**

We can partly corroborate this. The reported 32-channel figures match a committed run exactly:
`results/cnn_10000bp_mean_dilated_v2.json` records test MAE 0.2281 on all sites and 0.1957 on
alternative sites, so the control is the 10 kb `dilated` model and the comparison is anchored to a
real result in the repository.

The 64-channel side could not be located. We searched every branch, every commit reachable from any
ref, every dangling object, the stash and the reflog: **no blob in the repository contains a model
configuration with 64 channels**, and no result file carries MAE 0.2316 or 0.2024 as a test metric.
The most likely explanation is that the run was executed locally and its result file was never
committed — consistent with how the other long-context runs reached the repository (as file uploads
after the fact).

We therefore report this as a **teammate-reported result that we could not independently verify**, and
we do not use it in any table, figure or conclusion. It is not evidence that the experiment was not
performed; it is a gap in what was committed. If the JSON can be recovered before submission it should
be added to `results/` and folded into Table 2. As it stands, its direction is consistent with the rest
of our findings — extra capacity without extra context did not help at our scale.

---

## 6. Against the professor's feedback

| Item | Status |
|---|---|
| Add Pangolin to related work; treat usage prediction as prior art | **Done** — zero-shot baseline and fine-tuning starting point |
| Use SpliceAI's 80 / 400 / 2k / 10k window sizes | **Done** — Figure 2 |
| Use ENCODE's processed GRCh38 BAMs | **Done** — ENCFF864OUS, ENCFF696CSX |
| Report sites passing the filter in the interim report | **Done** — 148,422 genome-wide |
| Report replicate agreement next to every result | **Done** — §3.1, Figure 1 |
| Hold out chr1, 3, 5, 7, 9 | **Done** — and leakage verified three ways (§2.10) |
| MaxEntScan features in the local baseline | **Done** — 23-mer acceptor score |
| Pretrained SpliceAI correlated with usage | **Done** — Pearson 0.5579 |
| Pretrained Pangolin, per tissue, flagged as cross-tissue | **Done** — four tissues plus their mean |
| BCE loss rather than squared error | **Done** — `binary_cross_entropy_with_logits` |
| Evaluate on alternative sites separately | **Done** — every table and figure |
| A few random seeds per window size, for error bars | **Not done** — single seed (§4.1) |
| HepG2 as a second cell line / two output heads | **Not done** — scoped out |
| Donors and acceptors reported separately | **Partly** — acceptors only (§2.1) |
| Which site types gain from context (Phase 5) | **Not done** |
| Attribution: ISM / Integrated Gradients / TF-MoDISco (Phase 5) | **Not done** |

---

## 7. Conclusions

1. **Sequence predicts usage, well above chance.** Against a training-mean baseline at R² ≈ 0, local
   features reach Pearson 0.31, a 2 kb CNN 0.45, and a fine-tuned Pangolin 0.65 on held-out
   chromosomes.
2. **Context matters, and the gain is front-loaded.** 80 → 400 bp is worth +0.082 Pearson;
   400 bp → 2 kb +0.029; 2 kb → 10 kb nothing at our capacity and budget. A 400 bp model restricted to
   80 bp of visible sequence collapses onto the 80 bp model, confirming that window width — not
   capacity — is what these experiments vary.
3. **Transfer beats architecture search at our scale.** Zero-shot Pangolin, never exposed to a K562
   label, beats every network we trained from scratch; five epochs of fine-tuning adds another 0.05
   Pearson and doubles R². For a one-semester project, starting from a pretrained splicing model was
   worth more than every architecture change we tried combined.
4. **Fine-tuning fixes calibration more than ranking.** The large movement is R² on alternative sites,
   from −1.09 to −0.15: zero-shot Pangolin knows the order of sites but not the K562 scale.
5. **Intermediate-usage sites are the open problem.** Every model is far weaker there, the best R² is
   still negative, and the labels themselves are least reproducible there (r = 0.649). Whether this is
   a modelling failure or a measurement limit is unresolved and is the first thing we would attack next.

---

## References

1. Jaganathan, K., Kyriazopoulou Panagiotopoulou, S., McRae, J.F., *et al.* (2019). Predicting splicing
   from primary sequence with deep learning. *Cell* **176**(3), 535–548.
   doi:10.1016/j.cell.2018.12.015
2. Zeng, T. & Li, Y.I. (2022). Predicting RNA splicing from DNA sequence using Pangolin.
   *Genome Biology* **23**, 103. doi:10.1186/s13059-022-02664-4
3. Alqassem, I., Sonthalia, Y., Klitzke-Feser, E., Shim, H. & Canzar, S. (2021). McSplicer: a
   probabilistic model for estimating splice site usage from RNA-seq data. *Bioinformatics*
   **37**(14), 2004–2011. doi:10.1093/bioinformatics/btab050
4. Yeo, G. & Burge, C.B. (2004). Maximum entropy modeling of short sequence motifs with applications to
   RNA splicing signals. *Journal of Computational Biology* **11**(2–3), 377–394.
   doi:10.1089/1066527041410418
5. ENCODE Project Consortium (2012). An integrated encyclopedia of DNA elements in the human genome.
   *Nature* **489**, 57–74. doi:10.1038/nature11247 — experiment ENCSR000AEO.
6. Frankish, A., Diekhans, M., Ferreira, A.-M., *et al.* (2019). GENCODE reference annotation for the
   human and mouse genomes. *Nucleic Acids Research* **47**(D1), D766–D773. doi:10.1093/nar/gky955

---

## Figure captions

**Figure 1 — Replicate agreement and label reliability.**
(a) Density of per-site acceptor usage in replicate 1 against replicate 2 across the 42,738 held-out
test sites; colour is sites per hexagonal bin on a log scale, dashed line is y = x. Pearson 0.898,
Spearman 0.886. (b) Replicate correlation (blue) and the implied Spearman–Brown ceiling on Pearson
against the replicate mean (orange), by minimum read support across the two replicates. Reliability is
lowest in the 1–5 read bin (r = 0.782). (c) Number of test sites in each support bin; 71 % of test
sites carry at least 20 reads in both replicates. Source: `results/person_b_acceptors_all.tsv`.

**Figure 2 — Model performance against sequence-context length.**
Test Pearson on the genome-wide held-out set (chr1, 3, 5, 7, 9) against input window width, on a log
axis, for the three architecture families. (a) All 42,738 test sites. (b) The 20,693 alternative sites
(usage 0.1–0.9). Values for the `deep` family are labelled; all values appear in Table 2. Performance
rises steeply from 80 bp to 400 bp, more slowly to 2 kb, and does not improve at 10 kb. Note that
epoch budgets were not held constant across widths (§3.3).

**Figure 3 — Full versus masked context.**
Test Pearson on all 42,738 held-out sites. Each bar is a **separate model retrained from scratch** with
its flanking sequence replaced by all-zero one-hot columns; architecture, input length and parameter
count are identical within each group, so only the visible window differs. Blue bars are unmasked
controls. Restricting a 400 bp model to 80 bp of visible sequence (0.330) reproduces the 80 bp model
(0.333). The two 10 kb groups disagree about whether masking helps; the `dilated` runs had not
converged (§3.4).

**Figure 4 — All model families on one test set.**
Pearson against the replicate-mean target on the 23,474 held-out chr1+chr3 sites — the only rows on
which SpliceAI and zero-shot Pangolin were scored, so every bar is computed on identical sites with an
identical target. Blue is all sites, orange the 11,344 alternative sites. Right-hand labels give each
model's exposure to our labels. Local baselines use the genome-wide fit (§3.2).

**Figure 5 — Fine-tuning the Pangolin brain usage head.**
Scored on held-out chr1+chr3; blue all sites, orange alternative sites. "init 1/2/3" are Pangolin's
three published weight files, each fine-tuned separately on the identical chromosome split — **these
are different initialisations, not cross-validation folds** — and "mean of 3" is their ensemble.
(a) Pearson: +0.056 over zero-shot. (b) R²: the large movement, from 0.19 to 0.43 on all sites and
from −1.09 to −0.15 on alternative sites. (c) MAE. Fine-tuning repairs calibration more than ranking.

---

## Appendix — provenance

`results/final_experiment_summary.md` holds the full inventory: every result file with the commit that
wrote it, per-run architecture and training settings, validation-versus-test metrics for all 15 v2
CNNs, and the v1 CNN runs (which recorded only MAE and RMSE and so appear in no table here).

Regenerate the quantitative artefacts of this report with:

```bash
python -m analysis.final_table
```

```bash
python results/figures/make_figures.py
```

Both read only committed files. The fine-tuned Pangolin artefacts live on branch
`results/pangolin-finetune-brain-fold1` and must be checked out into `results/` first; they were not
merged into `main` as of 18 December 2026.
