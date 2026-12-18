# Consolidated experiment summary — quantitative acceptor splice-site usage in K562

**Prepared:** 18 December 2026, for the final report and the 7-minute video.
**Question:** can genomic sequence alone predict quantitative acceptor splice-site usage in K562?

Every number in this file was read from a committed result file or recomputed from committed
per-site predictions. Nothing is estimated, interpolated or carried over from memory. Where a
number was recomputed here rather than read from a teammate's file, it is marked and the method is
stated. Where an experiment was planned but not run, it is listed as not run rather than filled in.

## 1. Sources: branches, commits, files

Fetched 18 Dec 2026. `origin/main` is at **`1ee347e`** (merge of PR #7, 17 Dec 2026).

| Branch | Head | In `main`? | Holds |
|---|---|---|---|
| `main` | `1ee347e` | — | labels, splits, baselines, all CNNs, SpliceAI + zero-shot Pangolin |
| `results/pangolin-finetune-brain-fold1` | `837777b` | **no** (2 commits ahead) | the three fine-tuned Pangolin runs |
| `neelofar/pretrained-baselines` | `df2d66f` | **no** (1 commit ahead) | Pangolin rows added to the Nov pretrained report |
| `claude/data-verification` | `ebe8a18` | yes | superseded |
| `claude/nifty-wozniak-yflu5c` | `2f09ca5` | yes | superseded |

Result files and the commit that last wrote each:

| File | Commit | Date | Author | Contents |
|---|---|---|---|---|
| `results/person_b_acceptors_all.tsv` | `17db47a` | 11-16 | Anh Nguyen | 148,422 genome-wide acceptor labels (both replicates) |
| `results/person_b_acceptors_chr1-4.tsv` | `97cb4ac` | 11-13 | — | 39,382 chr1–4 labels (earlier handoff) |
| `results/replicate_qc_chr1-4.json` / `.txt` | `97cb4ac` | 11-13 | — | replicate agreement, support bins, chr1–4 only |
| `results/support_bins_chr1-4.tsv` | `97cb4ac` | 11-13 | — | agreement by read-support bin |
| `results/sequence_qc_all.json` | `17db47a` | 11-16 | Anh Nguyen | 148,422 × 10,000 bp encoded windows, 99.29 % canonical AG |
| `results/split_settings_all.json`, `split_counts_all.tsv` | `17db47a` | 11-16 | Anh Nguyen | genome-wide chromosome split |
| `results/split_settings_chr1-4.json`, `split_counts_chr1-4.tsv` | `1561ba2` | 11-13 | Zala Bhan | earlier chr1–4 split |
| `results/baseline_metrics_all.tsv`, `baseline_settings_all.json` | `504b86f` | 12-17 | Anh Nguyen | local baselines, genome-wide fit |
| `results/baseline_metrics_chr1-4.tsv`, `baseline_settings_chr1-4.json` | `17db47a` | 11-16 | Anh Nguyen | local baselines, chr2-only fit |
| `results/cnn_80bp_mean.json`, `cnn_400bp_mean.json` | `17db47a` | 11-16 | Anh Nguyen | v1 CNNs — MAE/RMSE only |
| `results/cnn_80bp_mean_full_context.json`, `cnn_400bp_mean_full_context.json` | `ea9d730` | 12-15 | Anh Nguyen | v1 full-window CNNs — MAE/RMSE only |
| `results/cnn_80bp_mean_dilated_v2.json`, `cnn_400bp_mean_*_v2.json` | `53d992d`, `ea9d730` | 12-15 | Anh Nguyen | v2 80/400 bp dilated, masked, local_global |
| `results/cnn_2000bp_mean_dilated_v2.json`, `cnn_10000bp_mean_dilated*_v2.json` | `733b6d9` | 12-14 | Zala Bhan | 2 kb and 10 kb dilated, incl. masked 10 kb |
| `results/cnn_2000bp_mean_local_global_v2.json`, `cnn_400bp_mean_local_global_v2.json` | `53d992d` | 12-15 | Anh Nguyen | local_global |
| `results/cnn_2000bp_mean_deep_v2.json`, `cnn_10000bp_mean_local_global_v2.json` | `4fa18b1` | 12-16 | Anh Nguyen | deep 2 kb, local_global 10 kb |
| `results/cnn_10000bp_mean_deep*_v2.json` | `15b234f` | 12-17 | Anh Nguyen | **10 kb context-window sweep** (full, visible 2 kb, visible 400 bp) |
| `results/cnn_80bp_mean_deep_v2.json`, `cnn_400bp_mean_deep_v2.json` | `27b103a` | 12-17 | Anh Nguyen | deep 80 / 400 bp |
| `results/pretrained_metrics_test_chr1_chr3.tsv` | `0a99e26` | 11-14 | — | SpliceAI + chr2-only baselines |
| `results/pretrained_metrics_pangolin_test_chr1_chr3.tsv` | `1f9d4fc` | 12-16 | Anh Nguyen | zero-shot Pangolin, 4 tissues + mean |
| `results/pretrained_offsets_pangolin_test_chr1_chr3.tsv` | `1f9d4fc` | 12-16 | Anh Nguyen | offset check, all outputs peak at the locus |
| `results/model_comparison.tsv` | `a018c2f` | 12-17 | Anh Nguyen | consolidated CNN + baseline + SpliceAI table |
| `results/pangolin_finetuned_brain_fold{1,2,3}_mean.json` + `_predictions.tsv.gz` | `3a1587e` | 12-17 | Anh Nguyen | **fine-tuned Pangolin (branch only)** |

Code: `models/cnn_v2.py` `f3a5279`, `models/train_cnn_v2.py` `e455205`,
`models/finetune_pangolin.py` `1bdd917`, `models/pretrained_baselines.py` `4fa18b1`,
`models/baseline.py` `c80cf72`, `models/compare_models_v2.py` `837777b` (branch).

## 2. Labels and replicate QC

McSplicer was run per replicate on ENCODE ENCSR000AEO K562 poly(A)+ RNA-seq
(BAMs ENCFF864OUS rep1, ENCFF696CSX rep2), GRCh38 no-alt, GENCODE v29, reverse-stranded.
The label is McSplicer's internal-acceptor usage; the modelling target throughout is the
**mean of the two replicates**, `(usage_rep1 + usage_rep2) / 2`.

`results/person_b_acceptors_all.tsv` holds 148,422 sites. Verified here: every row has
`in_primary_qc = True` and `also_transcript_start = False`, so the genome-wide table is already
the clean primary-QC set, across 24 chromosomes. Target distribution: mean 0.696, median 0.837,
30.4 % of sites at or above 0.95, 7.8 % at or below 0.05, 48.4 % in the alternative band 0.1–0.9.
`sequence_qc_all.json` reports 99.29 % of windows carry a canonical AG at the locus (equal across
strands), no padded sites and 50 sites with a non-ACGT base in the 10 kb window.

Replicate agreement from `replicate_qc_chr1-4.json` (chr1–chr4 only, 62,557 union sites,
56,887 matched, 39,382 primary):

| Set | n | Pearson | Spearman | median abs diff |
|---|---|---|---|---|
| all matched | 56,887 | 0.9015 | 0.9052 | 0.0222 |
| nonzero support in both | 39,971 | 0.9050 | 0.8902 | 0.0294 |
| primary QC | 39,382 | 0.9049 | 0.8904 | 0.0294 |

Agreement rises monotonically with read support, from Pearson 0.73 in the support-1 bin to 0.979
at ≥2,048 reads. Recomputed here from the committed genome-wide table, since no genome-wide QC
file exists: Pearson 0.8917 over all 148,422 sites, 0.8984 over the 42,738 test sites, 0.9049 over
the 23,474 chr1+chr3 sites. These are reproducibility benchmarks for the labels, not a model ceiling.

`docs/cnn_architecture_improvements.md` additionally converts replicate agreement into an explicit
Pearson ceiling with the Spearman–Brown formula. Reproduced exactly here: test all
r = 0.8984 → reliability 0.9465 → ceiling 0.9729; test alternative r = 0.6490 → reliability 0.7871 →
ceiling 0.8872. Treat this as an upper bound only under its own assumption — that replicate
disagreement is independent noise. Shared biases (the same annotation, the same EM model, the same
library protocol in both replicates) are not captured, so the true achievable correlation is lower
than 0.97. The drop from 0.97 to 0.89 between all sites and alternative sites is the honest part of
this analysis: intermediate-usage sites are measured much less reliably.

## 3. Splits, targets, sample sizes

Splits are assigned purely by chromosome in `src/make_splits.py` — test first, then validation,
everything else train. Two split regimes exist in the repo:

| Regime | Train | Validation | Test | n train / val / test |
|---|---|---|---|---|
| **Genome-wide** (`split_settings_all.json`) — all CNNs, the fine-tuned Pangolin, the refit baselines | chr6, chr8, chr10–22, chrX, chrY | chr2, chr4 | chr1, chr3, chr5, chr7, chr9 | 89,776 / 15,908 / 42,738 |
| **chr1–4** (`split_settings_chr1-4.json`) — the November baselines used in the SpliceAI/Pangolin report | chr2 | chr4 | chr1, chr3 | 10,872 / 5,036 / 23,474 |

Test subset sizes: genome-wide test 42,738 sites, of which 20,693 are alternative (0.1–0.9);
chr1+chr3 test 23,474 sites, of which 11,344 are alternative. Both verified by recount here.
Metrics everywhere come from `analysis.evaluate.evaluate_predictions`, which drops non-finite pairs
and defines the alternative subset from the observed target inclusive of both endpoints.

## 4. Leakage check — chr1 and chr3

Asked for explicitly, checked three ways.

1. **By construction.** `src/make_splits.py` assigns `split` from the chromosome alone. chr1 and
   chr3 are in `test_chromosomes` in both split files, so no site on them can enter train or
   validation. `models/train_cnn_v2.py:split_rows` and `models/finetune_pangolin.py` both select rows
   by that `split` column only.
2. **Empirically, from the fine-tuned model's own output.** The three committed prediction files
   each contain 42,738 test rows (chr1, chr3, chr5, chr7, chr9) and 15,908 validation rows
   (chr2, chr4). **Zero chr1 or chr3 rows appear outside the test split in any of the three.**
3. **Reproduction.** Recomputing the genome-wide test metrics from those prediction files
   reproduces the values in the authors' JSON exactly (fold 1: Pearson 0.6350, Spearman 0.4879,
   R² 0.3984, MAE 0.1862). The prediction files and the reported metrics therefore describe the
   same rows.

**Conclusion: chr1 and chr3 were not used for fine-tuning, and the test numbers on them are
held-out.** Two caveats that belong in the write-up:

- The **pretrained** SpliceAI and Pangolin weights held out chr1, 3, 5, 7 and 9 in their original
  training (Jaganathan et al. 2019; Zeng & Li 2022), which is why those chromosomes were chosen as
  our test set. But our *train* chromosomes (chr6, chr8, chr10–22, chrX) and our *validation*
  chromosomes (chr2, chr4) **were** in their training data. The fine-tuned model's **validation**
  numbers are therefore optimistic, and fold selection on chr2/chr4 is selection on data the trunk
  has seen. Its **test** numbers are clean. `models/finetune_pangolin.py` states this in its own
  docstring; the final report should repeat it rather than bury it.
- Checkpoint selection for the fine-tune used validation MAE (`select_by: mae`) on chr2+chr4, so the
  point above applies to which epoch was picked, not only to the reported validation metrics.

## 5. Results

Metrics as committed. "alt" = alternative subset, usage 0.1–0.9. In Table A the n column is the
all-sites count (42,738); the alternative columns are over 20,693 sites. In Table B the counts are
23,474 and 11,344.

### Table A — held-out genome-wide test set (chr1, 3, 5, 7, 9)

| Model | n | Pearson | Spearman | R² | MAE | Pearson (alt) | Spearman (alt) | R² (alt) | MAE (alt) |
|---|---|---|---|---|---|---|---|---|---|
| Training mean (genome-wide fit) | 42,738 | – | – | -0.0019 | 0.2733 | – | – | -0.1114 | 0.1891 |
| Ridge, local features | 42,738 | 0.2631 | 0.1823 | 0.0687 | 0.2578 | 0.1748 | 0.1266 | -0.1569 | 0.1894 |
| Gradient boosting, local features | 42,738 | 0.3107 | 0.2105 | 0.0963 | 0.2528 | 0.2117 | 0.1666 | -0.1400 | 0.1865 |
| CNN 80 bp dilated | 42,738 | 0.3330 | 0.2270 | 0.1060 | 0.2433 | 0.2095 | 0.1625 | -0.2677 | 0.1930 |
| CNN 80 bp deep | 42,738 | 0.3369 | 0.2270 | 0.1114 | 0.2446 | 0.2198 | 0.1651 | -0.2223 | 0.1899 |
| CNN 400 bp dilated | 42,738 | 0.3912 | 0.2920 | 0.1449 | 0.2341 | 0.2679 | 0.2219 | -0.2704 | 0.1927 |
| CNN 400 bp dilated, visible 80 bp | 42,738 | 0.3299 | 0.2179 | 0.0991 | 0.2416 | 0.2067 | 0.1518 | -0.3161 | 0.1957 |
| CNN 400 bp local_global | 42,738 | 0.4100 | 0.3050 | 0.1511 | 0.2286 | 0.2692 | 0.2271 | -0.3576 | 0.1988 |
| CNN 400 bp deep | 42,738 | 0.4184 | 0.3128 | 0.1476 | 0.2264 | 0.2712 | 0.2431 | -0.4175 | 0.2021 |
| CNN 2 kb local_global | 42,738 | 0.4187 | 0.3218 | 0.1651 | 0.2288 | 0.2804 | 0.2444 | -0.2945 | 0.1942 |
| CNN 2 kb deep | 42,738 | 0.4470 | 0.3479 | 0.1779 | 0.2204 | 0.3015 | 0.2840 | -0.3815 | 0.1997 |
| CNN 10 kb local_global | 42,738 | 0.4117 | 0.3091 | 0.1569 | 0.2284 | 0.2803 | 0.2381 | -0.3107 | 0.1948 |
| CNN 10 kb deep | 42,738 | 0.4357 | 0.3460 | 0.1734 | 0.2237 | 0.2903 | 0.2640 | -0.3410 | 0.1971 |
| CNN 10 kb deep, visible 2 kb | 42,738 | 0.3969 | 0.3061 | 0.1492 | 0.2319 | 0.2658 | 0.2263 | -0.2834 | 0.1917 |
| CNN 10 kb deep, visible 400 bp | 42,738 | 0.4300 | 0.3261 | 0.1733 | 0.2283 | 0.2792 | 0.2505 | -0.3028 | 0.1945 |
| CNN 2 kb dilated † | 42,738 | 0.4104 | 0.3168 | 0.1600 | 0.2308 | 0.2756 | 0.2364 | -0.2776 | 0.1935 |
| CNN 10 kb dilated † | 42,738 | 0.4212 | 0.3331 | 0.1637 | 0.2281 | 0.2800 | 0.2502 | -0.3067 | 0.1957 |
| CNN 10 kb dilated, visible 2 kb † | 42,738 | 0.4439 | 0.3460 | 0.1816 | 0.2229 | 0.2954 | 0.2656 | -0.3440 | 0.1972 |
| Pangolin brain fine-tuned, fold 1 ‡ | 42,738 | 0.6350 | 0.4879 | 0.3984 | 0.1862 | 0.4350 | 0.3992 | -0.1860 | 0.1834 |
| Pangolin brain fine-tuned, fold 2 ‡ | 42,738 | 0.6409 | 0.5017 | 0.4065 | 0.1847 | 0.4461 | 0.4159 | -0.1748 | 0.1831 |
| Pangolin brain fine-tuned, fold 3 ‡ | 42,738 | 0.6410 | 0.5019 | 0.4057 | 0.1855 | 0.4401 | 0.4073 | -0.1764 | 0.1835 |
| **Pangolin brain fine-tuned, mean of 3 folds** ‡§ | 42,738 | 0.6531 | 0.5105 | 0.4248 | 0.1835 | 0.4542 | 0.4194 | -0.1316 | 0.1795 |

† From the run's own JSON; these three are **absent from `results/model_comparison.tsv`**.
‡ Fine-tuned Pangolin lives only on `results/pangolin-finetune-brain-fold1`, not in `main`.
§ Recomputed here from the committed per-site predictions with
`analysis.evaluate.regression_metrics`; the per-fold genome-wide rows reproduce the authors' JSON
exactly, and the mean-of-3-folds row is the ensemble that `models/compare_models_v2.py` on that
branch is written to produce but whose output table was never committed.

### Table B — held-out chr1 + chr3 only (the SpliceAI / Pangolin comparison set)

| Model | n | Pearson | Spearman | R² | MAE | Pearson (alt) | Spearman (alt) | R² (alt) | MAE (alt) |
|---|---|---|---|---|---|---|---|---|---|
| Training mean (genome-wide fit) | 23,474 | – | – | -0.0007 | 0.2763 | – | – | -0.1252 | 0.1933 |
| Ridge, local features | 23,474 | 0.2619 | 0.1793 | 0.0682 | 0.2607 | 0.1803 | 0.1324 | -0.1648 | 0.1929 |
| Gradient boosting, local features | 23,474 | 0.3162 | 0.2181 | 0.0999 | 0.2552 | 0.2224 | 0.1805 | -0.1411 | 0.1893 |
| CNN 80 bp dilated | 23,474 | 0.3424 | 0.2360 | 0.1113 | 0.2455 | 0.2201 | 0.1732 | -0.2688 | 0.1960 |
| CNN 80 bp deep | 23,474 | 0.3465 | 0.2333 | 0.1178 | 0.2466 | 0.2288 | 0.1755 | -0.2249 | 0.1928 |
| CNN 400 bp dilated | 23,474 | 0.4002 | 0.2998 | 0.1521 | 0.2360 | 0.2672 | 0.2272 | -0.2824 | 0.1967 |
| CNN 400 bp dilated, visible 80 bp | 23,474 | 0.3387 | 0.2243 | 0.1041 | 0.2438 | 0.2147 | 0.1602 | -0.3198 | 0.1988 |
| CNN 400 bp local_global | 23,474 | 0.4216 | 0.3161 | 0.1586 | 0.2304 | 0.2753 | 0.2344 | -0.3690 | 0.2030 |
| CNN 400 bp deep | 23,474 | 0.4230 | 0.3138 | 0.1514 | 0.2282 | 0.2706 | 0.2492 | -0.4314 | 0.2059 |
| CNN 2 kb local_global | 23,474 | 0.4279 | 0.3301 | 0.1720 | 0.2303 | 0.2870 | 0.2543 | -0.3056 | 0.1982 |
| CNN 2 kb deep | 23,474 | 0.4544 | 0.3572 | 0.1828 | 0.2222 | 0.2947 | 0.2816 | -0.4030 | 0.2044 |
| CNN 10 kb local_global | 23,474 | 0.4217 | 0.3164 | 0.1630 | 0.2302 | 0.2837 | 0.2432 | -0.3257 | 0.1991 |
| CNN 10 kb deep | 23,474 | 0.4459 | 0.3565 | 0.1819 | 0.2248 | 0.2926 | 0.2711 | -0.3503 | 0.2007 |
| CNN 10 kb deep, visible 2 kb | 23,474 | 0.4048 | 0.3132 | 0.1532 | 0.2337 | 0.2707 | 0.2369 | -0.2981 | 0.1956 |
| CNN 10 kb deep, visible 400 bp | 23,474 | 0.4402 | 0.3339 | 0.1832 | 0.2294 | 0.2784 | 0.2542 | -0.3145 | 0.1983 |
| Training mean (chr2-only fit) ¶ | 23,474 | – | – | -0.0013 | 0.2709 | – | – | -0.1960 | 0.1954 |
| Ridge, local features (chr2-only fit) ¶ | 23,474 | 0.2519 | 0.1704 | 0.0633 | 0.2611 | 0.1876 | 0.1432 | -0.1563 | 0.1919 |
| Gradient boosting (chr2-only fit) ¶ | 23,474 | 0.2857 | 0.1884 | 0.0813 | 0.2570 | 0.2080 | 0.1653 | -0.1614 | 0.1907 |
| SpliceAI (zero-shot) | 23,474 | 0.5579 | 0.3957 | – | – | 0.3480 | 0.2848 | – | – |
| Pangolin heart (zero-shot) | 23,474 | 0.5952 | 0.4347 | 0.1835 | 0.1953 | 0.3812 | 0.3300 | -1.1259 | 0.2676 |
| Pangolin liver (zero-shot) | 23,474 | 0.5935 | 0.4303 | 0.2182 | 0.1953 | 0.3781 | 0.3249 | -0.9406 | 0.2499 |
| Pangolin brain (zero-shot) | 23,474 | 0.5985 | 0.4361 | 0.1941 | 0.1949 | 0.3857 | 0.3328 | -1.0862 | 0.2646 |
| Pangolin testis (zero-shot) | 23,474 | 0.5981 | 0.4376 | 0.2314 | 0.1929 | 0.3849 | 0.3334 | -0.9395 | 0.2509 |
| **Pangolin mean of 4 tissues** (zero-shot) | 23,474 | 0.6014 | 0.4420 | 0.2234 | 0.1927 | 0.3866 | 0.3374 | -0.9854 | 0.2552 |
| Pangolin brain fine-tuned, fold 1 ‡§ | 23,474 | 0.6351 | 0.4838 | 0.3975 | 0.1874 | 0.4291 | 0.3848 | -0.2136 | 0.1879 |
| Pangolin brain fine-tuned, fold 2 ‡§ | 23,474 | 0.6414 | 0.5043 | 0.4056 | 0.1858 | 0.4435 | 0.4095 | -0.1937 | 0.1868 |
| Pangolin brain fine-tuned, fold 3 ‡§ | 23,474 | 0.6444 | 0.5079 | 0.4105 | 0.1861 | 0.4361 | 0.4025 | -0.1903 | 0.1870 |
| **Pangolin brain fine-tuned, mean of 3 folds** ‡§ | 23,474 | 0.6541 | 0.5128 | 0.4252 | 0.1846 | 0.4496 | 0.4116 | -0.1540 | 0.1835 |

¶ The November baselines, trained on chr2 alone and validated on chr4. The unmarked baseline rows
at the top of the table are the December refit on the genome-wide training chromosomes. **Both are
scored on the same 23,474 test sites**; they differ only in how much data the baseline itself saw.

### Table C — validation vs held-out test, v2 CNNs

Validation is chr2+chr4 (15,908 sites); test is the five held-out chromosomes (42,738).

| Model | Best epoch / total | Pearson (val) | Spearman (val) | R² (val) | MAE (val) | Pearson (test) | Δ test − val |
|---|---|---|---|---|---|---|---|
| CNN 10000bp_deep | 19/30 | 0.4171 | 0.3167 | 0.1558 | 0.2217 | 0.4357 | +0.0186 |
| CNN 10000bp_deep_visible2000bp | 12/30 | 0.3836 | 0.2786 | 0.1387 | 0.2277 | 0.3969 | +0.0133 |
| CNN 10000bp_deep_visible400bp | 29/30 | 0.4136 | 0.3038 | 0.1584 | 0.2246 | 0.4300 | +0.0164 |
| CNN 10000bp_dilated | 20/20 | 0.4080 | 0.3098 | 0.1528 | 0.2253 | 0.4212 | +0.0132 |
| CNN 10000bp_dilated_visible2000bp | 20/20 | 0.4299 | 0.3329 | 0.1673 | 0.2198 | 0.4439 | +0.0140 |
| CNN 10000bp_local_global | 10/20 | 0.3952 | 0.2872 | 0.1411 | 0.2248 | 0.4117 | +0.0165 |
| CNN 2000bp_deep | 30/60 | 0.4342 | 0.3275 | 0.1625 | 0.2174 | 0.4470 | +0.0128 |
| CNN 2000bp_dilated | 19/20 | 0.3894 | 0.2852 | 0.1426 | 0.2281 | 0.4104 | +0.0210 |
| CNN 2000bp_local_global | 14/20 | 0.4047 | 0.3004 | 0.1517 | 0.2239 | 0.4187 | +0.0140 |
| CNN 400bp_deep | 44/60 | 0.4149 | 0.3028 | 0.1439 | 0.2217 | 0.4184 | +0.0035 |
| CNN 400bp_dilated | 13/50 | 0.3743 | 0.2649 | 0.1296 | 0.2297 | 0.3912 | +0.0169 |
| CNN 400bp_dilated_visible80bp | 16/20 | 0.3182 | 0.1982 | 0.0897 | 0.2360 | 0.3299 | +0.0117 |
| CNN 400bp_local_global | 15/20 | 0.3953 | 0.2789 | 0.1362 | 0.2243 | 0.4100 | +0.0148 |
| CNN 80bp_deep | 18/60 | 0.3362 | 0.2102 | 0.1108 | 0.2373 | 0.3369 | +0.0007 |
| CNN 80bp_dilated | 7/20 | 0.3175 | 0.2041 | 0.0938 | 0.2375 | 0.3330 | +0.0155 |

Test Pearson exceeds validation Pearson for every CNN, by +0.001 to +0.021. That direction is
consistent across all 15 runs, so it reflects a property of the two site sets — the validation
chromosomes are slightly harder, or their usage distribution is slightly narrower — not
overfitting to the test set. It does mean **validation numbers should not be quoted as if they
were test numbers, and the gap should not be read as generalisation headroom.**

### v1 CNNs — MAE and RMSE only

The v1 trainer recorded no correlations, so these cannot be placed in Tables A–C.

| Model | Validation MAE | Validation RMSE | Test MAE | Test RMSE |
|---|---|---|---|---|
| `cnn_80bp_mean` (v1) | 0.2401 | 0.3036 | 0.2468 | 0.3082 |
| `cnn_400bp_mean` (v1) | 0.2408 | 0.3037 | 0.2472 | 0.3080 |
| `cnn_80bp_mean_full_context` (v1) | 0.2392 | 0.3061 | 0.2451 | 0.3090 |
| `cnn_400bp_mean_full_context` (v1) | 0.2350 | 0.2986 | 0.2411 | 0.3026 |

`archive/cnn_v1/README.md` records one further v1 correlation, Pearson 0.297 for the 80 bp model,
"from an earlier `model_comparison.tsv`" — that table is no longer in the repo, so the number
cannot be re-derived and should not be quoted as a measured result.

## 6. What each experiment did, and what it shows

**Architectures.** All v2 models are 1-D CNNs over a one-hot window centred on the first exonic
base, predicting one scalar at the centre position. `dilated`: width-11 stem then one residual
block per power-of-two dilation. `local_global`: adds a separate local branch, a two-point special
case of multi-scale fusion. `deep`: `units_per_stage` residual units per dilation, each with two
convolutions, GroupNorm, a multi-scale head reading the centre column after the stem and after
every stage, and 5 positional channels encoding signed distance from the junction. All runs use
**32 channels and kernel 11**.

**80 bp and 400 bp baselines.** 80 bp deep reaches Pearson 0.3369 (test all), 400 bp deep 0.4184.
The jump from 80 to 400 bp is the single largest context gain in the whole project, +0.08 Pearson.
80 bp covers the AG and the polypyrimidine tract; 400 bp adds the branch point and more.

**2 kb and 10 kb.** 2 kb deep is the best CNN in the project: **0.4470** test all, 0.3015 alt.
10 kb deep is slightly *worse*, 0.4357 / 0.2903. The same ordering holds on chr1+chr3
(0.4544 vs 0.4459) and in validation (0.4342 vs 0.4171), so it is not a test-set artefact. But the
two runs are **not matched**: 2 kb deep has 105,441 parameters and ran 60 epochs (best at 30),
10 kb deep has 143,745 parameters and ran 30 epochs (best at 19). The 10 kb model had half the epoch
budget, so "context beyond 2 kb did not help" is entangled with "the 10 kb model trained for half as
long". Re-running 10 kb deep for 60 epochs is the one cheap experiment that would settle this.

**Full versus masked 10 kb.** Masking replaces the flanks with all-zero one-hot columns, keeping the
junction index and the parameter count fixed, so the comparison isolates information rather than
capacity. **These are models retrained from scratch with masked inputs, not full-context models
masked at inference time.** `--visible-context` is an argument of `models/train_cnn_v2.py`, the mask
is applied inside `forward()` so it is active during training, and it is stored in the checkpoint's
model config (`models/compare_models_v2.py` reads it back from there). Each masked run has its own
20- or 30-epoch training history, its own elapsed wall-clock time and its own checkpoint file. No
inference-time-only masking experiment exists in this repository. The two architectures disagree:

| Architecture | Full 10 kb | Visible 2 kb | Visible 400 bp |
|---|---|---|---|
| `deep` | **0.4357** | 0.3969 | 0.4300 |
| `dilated` | 0.4212 | **0.4439** | — |

For `deep`, hiding the flanks hurts, so the model uses distal sequence. For `dilated`, hiding the
flanks *helps* by +0.023. These point opposite ways and the experiment as it stands does not settle
which is right — see §7 for why the two are not comparable.

**Anh's 10 kb context-window sweep** (`15b234f`) is the best-controlled experiment in the project:
one architecture, identical parameter count (143,745), identical 30-epoch budget, one seed, three
visible widths. Within it: full 0.4357, visible 400 bp 0.4300, visible 2 kb 0.3969. The
non-monotonicity — 2 kb worse than both 400 bp and full — is not explained by context and is most
likely run-to-run variance; with one seed per setting it cannot be distinguished from a real effect.
Note also that the visible-400 bp run peaked at epoch 29 of 30, so it had not converged either. The 400 bp masking run at 400 bp context (`visible 80 bp`,
0.3299 vs 0.3912 unmasked) is a cleaner masking result: restricting a 400 bp model to 80 bp of
visible sequence costs 0.06 Pearson and lands it almost exactly on the 80 bp model (0.3330).

**32 versus 64 channels: reported by a teammate, not committed.** Zala reported a 32-vs-64-channel
comparison in the group chat: overall MAE rose from 0.2281 to 0.2316 and alternative-site MAE from
0.1957 to 0.2024, i.e. 64 channels was *worse* on both. The 32-channel side is corroborated exactly —
`results/cnn_10000bp_mean_dilated_v2.json` records test MAE 0.2281 (all) and 0.1957 (alternative), so
the control is the 10 kb `dilated` run. The 64-channel side could not be located: a search of every
branch, every commit reachable from any ref, every dangling object, the stash and the reflog found
**no blob containing a 64-channel model config**, and no result file carrying 0.2316 or 0.2024 as a
test metric. The most likely explanation is that the run was done locally and its JSON was never
committed, which is how the other long-context runs reached the repo (uploaded after the fact).
Treat it as **teammate-reported but not independently verified**: do not place it in a table or
figure, and do not claim the experiment was not performed. Separately, the `deep` runs used
`units_per_stage: 2` where the code default and the proposal are 4, so the capacity increase that
*was* committed is half the designed one.

**SpliceAI and Pangolin, zero-shot.** Scored with published weights, no fitting to our labels,
on chr1+chr3 only. SpliceAI predicts a splice-site *probability*, not usage, so only Pearson and
Spearman are meaningful: 0.5579 / 0.3957. Pangolin's per-tissue usage heads are on our 0–1 scale:
the four tissues fall within 0.005 Pearson of each other (0.5935–0.5985) and their mean is best at
0.6014 / 0.4420, R² 0.2234, MAE 0.1927. None of the four tissues is K562. The offset table confirms
every output peaks at our locus: the four usage heads score 0.728–0.752 at offset 0 and at most
0.0006 at ±1 and ±2, so the coordinate convention matches. (The four splice-probability heads in the
same table sit near 0.05 at the neighbouring offsets rather than at zero; they are not used for any
metric reported here.) On the alternative subset Pangolin ranks sites well (Pearson 0.3866)
but is badly calibrated — R² about −1 and MAE 0.2552, worse than predicting the training mean —
because it predicts about 0.75 on average where the truth averages 0.61.

These Pangolin numbers were produced twice, independently: once in November on
`neelofar/pretrained-baselines` (`df2d66f`) and once in December by Anh (`1f9d4fc`). The two agree
to within 0.0016 on every metric, the expected spread from bfloat16 inference. That is a genuine
reproducibility result and is worth one line in the report.

**Pangolin fine-tuning** (branch `results/pangolin-finetune-brain-fold1`, `3a1587e`). The brain
usage head (model number 5, 696,673 parameters, 10,001 bp input) was fine-tuned on our genome-wide
training chromosomes for 5 epochs, trunk frozen for the first epoch, lr 1e-4 (head 1e-3), bf16,
checkpoint chosen by validation MAE. **`fold` here means which of Pangolin's three published weight
files was the starting point — `final.{fold}.5.3.v2` — not a data fold.** All three runs use the
identical chromosome split; they are three initialisations, not cross-validation. Naming them
"folds" in the report without that sentence would be read as cross-validation by any reviewer.

Fine-tuning is the largest single gain in the project. On the genome-wide test set the three runs
land at Pearson 0.6350 / 0.6409 / 0.6410 and their mean at **0.6531**, against 0.4470 for the best
CNN and a zero-shot starting point of 0.6104 (that zero-shot figure is the `zero_shot_validation`
block in each JSON, measured on chr2+chr4 — see the caveat in §4, it is not a held-out number).
Comparing the same head before and after on chr1+chr3, brain zero-shot to brain fine-tuned
(mean of 3): Pearson 0.5985 → 0.6541, R² 0.1941 → 0.4252, alternative-subset R² −1.0862 → −0.1540,
alternative MAE 0.2646 → 0.1835. Fine-tuning fixes most, though not all, of the calibration problem.
Spread across the three initialisations is 0.006 Pearson, so the ensemble gain of +0.012 over the
best single run is real but small.

## 7. Flagged inconsistencies and gaps

1. **Two different baseline fits are both called "the baselines."** Gradient boosting on the same
   23,474 chr1+chr3 sites scores **0.2857** in `pretrained_metrics_test_chr1_chr3.tsv` (trained on
   chr2 alone, 10,872 sites) and **0.3162** in `model_comparison.tsv` (trained genome-wide, 89,776
   sites). Quoting the first next to SpliceAI and Pangolin flatters the pretrained models by about
   0.03 Pearson. The final report should use the genome-wide refit as *the* baseline and mention the
   chr2-only fit only as the earlier November figure.
2. **`results/pretrained_baselines_report.md` on `main` is stale.** It still carries a
   "Status (14 Nov 2026)" header and two table rows reading "Pangolin … pending", even though
   `main` now contains the finished Pangolin metrics. The completed version of that report exists
   on `neelofar/pretrained-baselines` (`df2d66f`) and was never merged. Anyone reading `main` today
   sees "pending" next to results that exist.
3. **Three CNN runs are missing from `model_comparison.tsv`**: `cnn_2000bp_dilated`,
   `cnn_10000bp_dilated` and `cnn_10000bp_dilated_visible2000bp`. The last of these is the
   **best 10 kb result in the project** (0.4439) and the only evidence that masking can help. Its
   absence from the consolidated table is why the full-vs-masked picture looks one-sided there.
4. **`model_comparison.tsv` contains no Pangolin rows at all**, zero-shot or fine-tuned, although
   `main` holds the zero-shot metrics. The script on the fine-tune branch was extended to read both
   pretrained tables and to score fine-tuned checkpoints, but its output
   (`results/model_comparison_v2.tsv`) was never generated or committed. Table B above fills that
   gap by recomputation.
5. **The architecture comparison is confounded by training budget and code version.** Epoch budgets
   differ across runs: 20, 30, 50 and 60. The 10 kb and 2 kb `dilated` runs were committed on 12-14
   (`733b6d9`), *before* `models/cnn_v2.py` was rewritten on 12-15 (`f3a5279`), and their JSONs lack
   the `learning_rate`, `scheduler`, `select_by` and `seed` fields the later runs record, so they
   came from an earlier trainer. They also ran on `mps` where the later runs used `cuda`. A `deep`
   versus `dilated` difference of 0.01–0.02 Pearson cannot be attributed to architecture under those
   conditions — which is exactly the size of the full-vs-masked disagreement in §6.
6. **Two runs stopped while still improving.** `cnn_10000bp_dilated` and
   `cnn_10000bp_dilated_visible2000bp` both report `best_epoch: 20` of 20 epochs — the last epoch was
   the best, so neither had converged. The masked run that beats everything at 10 kb is one of these.
7. **Single seed throughout.** Every v2 run that records a seed used `seed: 17`; the earlier runs
   record none. With the fine-tune spread at 0.006 Pearson across three initialisations as the only
   available estimate of run-to-run noise, differences below roughly 0.01 Pearson anywhere in
   Tables A and B should not be called improvements.
8. **Replicate QC is chr1–chr4 only.** No genome-wide QC file exists. The §2 genome-wide agreement
   figures were recomputed here for this summary; if the report quotes them, it should say so.
9. **Minor, but worth fixing before submission:** `models/finetune_pangolin.py` describes the target
   as "our K562/HepG2 usage targets". HepG2 is explicitly out of scope in `config.yaml` and
   `implementation_plan.md`, and no HepG2 data exists in the repo. The docstring is wrong, not the
   data.
10. **The fine-tuning results are not in `main`.** They are the headline result and sit on an
    unmerged branch with no pull request. Nothing in `main` references them.

## 8. What the experiments support — and what they do not

**Supported.**

- Sequence alone carries real signal about quantitative acceptor usage in K562. The training mean
  gives R² ≈ 0 by construction; local features reach Pearson 0.31, a 2 kb CNN 0.45, and a fine-tuned
  Pangolin 0.65 on the same held-out chromosomes.
- Context matters up to a point, and the gain is front-loaded. 80 → 400 bp is worth +0.08 Pearson;
  400 bp → 2 kb a further +0.03; 2 kb → 10 kb nothing (−0.01). Masking a 400 bp model down to 80 bp
  of visible sequence reproduces the 80 bp model almost exactly, which is a clean demonstration that
  the width of the window, not the parameter count, is what the context experiments are varying.
- Transfer from pretrained splicing models is large and cheap. Zero-shot Pangolin (0.6014 on
  chr1+chr3) beats every CNN trained from scratch here, with no fitting to our labels at all, and
  five epochs of fine-tuning adds another +0.05.
- Fine-tuning fixes calibration, not just ranking. Zero-shot Pangolin's alternative-subset R² of
  about −1 means its usage values are wrong in absolute terms even where its ranking is good;
  fine-tuning the brain head moves that to −0.15 and takes alternative MAE from 0.2646 to 0.1835.
- The labels are reproducible enough to model. Replicate Pearson is 0.89–0.90 overall, rising with
  read support.
- The pretrained Pangolin scoring is reproducible across two independent runs to within 0.0016.

**Not established.**

- **That 10 kb of context is useless.** 2 kb beats 10 kb in this setup, but at 32 channels,
  143,745 parameters and 30 epochs. SpliceAI uses roughly 700,000 parameters over the same 10 kb and
  reaches 0.558 zero-shot. The finding is "10 kb did not help *at this capacity and budget*", not
  "distal sequence does not matter".
- **Whether masking distal context helps or hurts.** `deep` and `dilated` disagree, and the two were
  trained with different budgets on different hardware from different code versions (§7.5).
- **Anything about model capacity, from committed evidence.** Every committed run uses 32 channels.
  The one 32-vs-64 comparison we have is teammate-reported and could not be located in any branch or
  object (§6); its direction (64 channels slightly worse) is consistent with the rest, but it carries
  no weight here until the result file is recovered.
- **That the alternative-site problem is solvable from sequence.** Every model is far worse on
  intermediate-usage sites, and most have negative R² there. The best alternative-subset R² in the
  project is −0.15. The labels are also least reliable exactly there (replicate r = 0.65 versus 0.90
  overall), so how much of the shortfall is the model and how much is the label is unresolved.
- **That any ranking among the CNNs within ~0.01 Pearson is real.** Single seed, varying budgets.
- **Anything about a second cell line, or about cell-type-specific context requirements.** The
  original question in `implementation_plan.md` included K562 versus HepG2; only K562 was run.
- **That the fine-tuned model generalises beyond held-out chromosomes of the same cell line.** It was
  selected on chromosomes its pretrained trunk had already seen, and evaluated on one cell line.

**Honest framing for the video.** The project answers "yes, and context helps up to about 2 kb, but
transfer learning beats architecture work by a wide margin." The strongest single plot is Pearson
versus context width with the pretrained and fine-tuned lines overlaid; the most important caveat is
the alternative-site column, where every number is weak.

## 9. Reproducing the recomputed numbers

Everything marked "recomputed here" came from committed files only:

```bash
git fetch --all
git checkout origin/results/pangolin-finetune-brain-fold1 -- results/pangolin_finetuned_brain_fold1_mean_predictions.tsv.gz
python -m analysis.evaluate --predictions results/pangolin_finetuned_brain_fold1_mean_predictions.tsv.gz --split test
```

The fine-tuned chr1+chr3 rows and the mean-of-3-folds rows in Tables A and B were computed by
filtering those prediction files to `chrom in {chr1, chr3}` and averaging the three folds'
`prediction` columns on their shared `site_id`, then calling
`analysis.evaluate.regression_metrics` — the same function every committed metric uses.
