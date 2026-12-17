# mlfungen

COMS W4762 (Machine Learning for Functional Genomics, Columbia) class project:
predicting quantitative splice-site usage from genomic sequence.

## Biological question

Can the genomic sequence around a splice site predict how much that site is
used (quantitative donor/acceptor usage) in K562 cells? And how much sequence
context is needed for an accurate prediction?

## Planned pipeline

1. **Data.** K562 RNA-seq from ENCODE experiment **ENCSR000AEO**, two
   biological replicates (processed alignments), plus the matching reference
   genome FASTA and gene annotation GTF.
2. **Labels.** Run [McSplicer](https://github.com/canzarlab/McSplicer)
   on each replicate to estimate usage for each donor and acceptor site.
3. **Replicate QC.** Measure how well the replicates agree before deciding
   whether and how to combine them. This agreement is a replicate-reproducibility
   (noise) benchmark for the labels, to report next to model results; it is not a
   strict limit on model performance.
4. **Dataset.** Filter by read support and build a site table
   (chrom, position, strand, site type, usage, coverage, gene).
5. **Sequences.** Extract windows around each site for each context
   length: 80 bp, 400 bp, 2 kb, 10 kb (the same lengths SpliceAI compared).
6. **Splits.** Chromosome-based train/validation/test split. The planned test
   chromosomes are chr1, 3, 5, 7, 9, the ones SpliceAI and Pangolin held out.
7. **Baselines first.** Mean predictor, then local-feature regression
   (MaxEntScan score, k-mers, GC content, exon/intron lengths).
8. **CNNs.** One model per context length, from the same architecture family.
9. **Comparisons (if practical).** MaxEntScan, Pangolin (and SpliceAI).
10. **Context analysis.** Which splice sites benefit from long-range
    sequence, and why.
11. *Possible later extension:* AlphaGenome. Not required now.

More detail is in [`implementation_plan.md`](implementation_plan.md).

## Current status

- [x] Repository structure, config, `.gitignore`, and requirements
- [x] McSplicer checked from its source and run on its example and on a real K562
      paired-end subset (`docs/mcsplicer_notes.md`)
- [x] ENCODE inputs chosen and checked: BAMs ENCFF864OUS / ENCFF696CSX, GRCh38,
      GENCODE v29, `GRCh38_no_alt_analysis_set_GCA_000001405.15`
      (`docs/encode_inputs.md`, `config.yaml`)
- [x] Decided: first regression target is internal **acceptor** usage only (McSplicer
      donor values are near-binary); K562 reads are counted strand-aware
- [x] Strand-aware McSplicer runner, internal-acceptor parser with read support, and label
      table builder (`docs/usage_labels.md`)
- [x] Both BAMs downloaded; chr1-4 processed in both replicates; interim replicate QC
      (`results/replicate_qc_chr1-4.*`, `figures/qc_[A-D]_*_chr1-4.png`)
- [x] The rest of the genome for both replicates (three genes failed in both
      replicates and are recorded by the runner)
- [ ] Evaluate a stricter read-support threshold using training and validation
      chromosomes. The current target averages the two replicate estimates.
- [x] GRCh38 sequence extraction for the 39,382 chr1-4 handoff sites, including
      strand orientation, four centred contexts, N handling and lazy one-hot encoding
- [x] Chromosome splitter, MaxEntScan/GC/k-mer baselines, and test-set regression metrics
- [x] Full-genome label handoff (148,422 primary-QC acceptors), sequence QC,
      chromosome splits, and local baseline results
- [x] 80 bp plain-CNN pilot; its three width-11 layers have a 31 bp receptive field
- [ ] Full 2 kb dilated-residual CNN training and the later 10 kb run

The compact full-genome handoff is committed as
`results/person_b_acceptors_all.tsv`. Raw McSplicer outputs, FASTA files,
prepared contigs, sequence arrays, and model checkpoints remain git-ignored.
The full split uses chr1/3/5/7/9 for test, chr2/4 for validation, and the
remaining chromosomes for training. The target is the mean of the two
replicate estimates on the primary-QC set; a stricter read-support threshold
is still an optional later analysis.

## Repository structure

```
mlfungen/
├── config.yaml              # project settings (experiment, contexts, splits, paths)
├── requirements.txt
├── implementation_plan.md   # detailed plan incl. instructor feedback
├── docs/
│   ├── mcsplicer_notes.md   # verified McSplicer behaviour + project decisions
│   └── encode_inputs.md     # ENCODE files, reference files, compatibility checks
├── data/                    # NOT committed (only the empty folders are)
│   ├── raw/                 #   downloaded BAM / FASTA / GTF
│   ├── interim/             #   McSplicer intermediate and raw outputs
│   └── processed/           #   final site tables, sequences, splits
├── src/
│   ├── config.py            # loads config.yaml
│   ├── download_data.py     # fetch ENCODE BAMs + reference files
│   ├── inspect_data.py      # sanity-check headers, contigs, read length
│   ├── run_mcsplicer.py     # exonRefine -> sigcount -> McSplicer
│   ├── parse_mcsplicer.py   # McSplicer CSV -> tidy per-site table
│   ├── build_dataset.py     # replicate agreement, filtering, labels
│   ├── extract_sequences.py # windows around each site, one-hot encoding
│   ├── make_splits.py       # chromosome-based splits
│   └── validation/          # small checks used to verify McSplicer and the inputs
├── models/
│   ├── baseline.py          # mean / MaxEntScan / local-feature regression
│   ├── cnn_v2.py            # full-context dilated residual CNN
│   ├── train_cnn_v2.py      # trainer with progress bars and ETA
│   └── compare_models_v2.py # checkpoint evaluation
├── tests/                   # unittest suite (python -m unittest discover -s tests)
├── archive/
│   └── cnn_v1/              # retired version one CNN, kept runnable; see its README
├── analysis/
│   ├── eda.py               # exploratory analysis and QC plots
│   └── evaluate.py          # metrics vs replicate benchmark
├── figures/
├── results/
└── notebooks/
```

## Setup for collaborators

```bash
git clone https://github.com/NeelofarTamboli/mlfungen.git
cd mlfungen
```

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

`src/validation` also needs `curl`. Check that the config loads:

```bash
python -c "from src.config import load_config; print(load_config()['dataset'])"
```

Run scripts from the repository root as modules, e.g.
`python -m src.download_data`. Some later-stage scripts still stop with
`NotImplementedError` until their required inputs or decisions are available.

### Person B: generate the training inputs

The existing `results/person_b_acceptors_all.tsv` contains the filtered
McSplicer usage estimates for both replicates. It also records each
acceptor's chromosome, position, and strand. Use those coordinates to
extract DNA from the matching GRCh38 FASTA and assign sites to chromosome
splits:

```bash
python -m src.run_part_b --steps download extract split
```

This creates `data/processed/person_b_acceptors_all.sequences.npy`, the
strand-oriented sequence array, and
`data/processed/person_b_acceptors_all.splits.tsv.gz`, which has the matching
site labels and train, validation, or test assignment. If a teammate still
has both files from the interim run, copy them together into `data/processed/`
so their row order stays aligned. With the handoff TSV already present,
regeneration requires the reference FASTA and skips McSplicer and baseline
training. Use `python -m src.run_part_b --steps baseline` if you also need
the comparison script's local-baseline predictions.

The earlier preliminary chr1-4 artifacts keep their own tag; to regenerate them:

```bash
python -m src.run_part_b \
  --sites results/person_b_acceptors_chr1-4.tsv \
  --tag chr1-4 \
  --validation chr4
```

Train the context-aware CNNs after the sequence and split artifacts exist. The
default architecture uses doubling dilations until its centre prediction can
see the full input. Sequence codes are memory-mapped and one-hot encoded per
batch, so the 2 kb run does not allocate the full dataset as floats.

```bash
python -m models.train_cnn_v2 --context 80 --target mean
python -m models.train_cnn_v2 --context 400 --target mean
python -m models.train_cnn_v2 --context 2000 --target mean
```

As an alternative, `local_global` fuses a dense encoder of the centered 80 bp
window with a dilated encoder of the full input window. It accepts any even
context larger than that 80 bp local window, so it can be paired with the
longer runs as well; the local branch adds a fixed ~81k parameters on top of
the dilated encoder. The default remains `dilated`:

```bash
python -m models.train_cnn_v2 --context 400 --target mean --architecture local_global
python -m models.train_cnn_v2 --context 2000 --target mean --architecture local_global
python -m models.train_cnn_v2 --context 10000 --target mean --architecture local_global
```

`--visible-context` masking is still only supported by the `dilated`
architecture.

Each command shows a progress bar with elapsed time, batch rate, and ETA across
training plus validation. It selects the best checkpoint by validation MAE and
writes `results/cnn_<context>bp_<target>_<architecture>_v2.pt` plus a JSON summary containing the
architecture, receptive field, best epoch, full metrics, and runtime. To check
the 2 kb pipeline quickly before the full multi-hour run:

```bash
python -m models.train_cnn_v2 --context 2000 --target mean \
  --epochs 2 --max-sites-per-split 512 --out results/cnn_2000bp_trial_v2.pt
```

Use `--architecture plain` only to reproduce the old pilot. Increasing that
model's input length does not increase its 31 bp receptive field.

The extractor stores only the largest 10 kb context as compact integer nucleotide
codes. The 80, 400 and 2,000 bp contexts are centred views, and one-hot arrays are
created per batch.

- **Push to GitHub:** source code, tests, README, and compact files such as
  `results/sequence_qc_*.json`, `results/split_counts_*.tsv`, and
  `results/baseline_metrics_*.tsv`.
- **Do not push:** the FASTA, prepared chromosomes, sequence arrays, feature
  matrices, split tables, or full prediction tables. They are reproducible,
  stored under `data/`, and already ignored by Git.

External tools (not pip packages) needed later: McSplicer (clone it into
`external/`, which is git-ignored) and samtools.

## Data rule: never commit biological data to Git

- BAM/CRAM/SAM, FASTQ, FASTA, GTF/GFF, index files, genomic tracks, large
  arrays, and model checkpoints are all in `.gitignore`. Everything under
  `data/` is ignored except the empty folder placeholders.
- Keep data in `data/raw`, `data/interim`, `data/processed`. Share it through
  the download scripts (with recorded accessions and checksums) or shared
  storage, not through Git.
- Never commit credentials, API keys, or tokens.
- Before committing, run `git status` and make sure no data files are staged.
  Do not use `git add -f` on data.
