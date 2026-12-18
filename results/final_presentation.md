# Seven-minute presentation — outline and script

**COMS W4762 · 18 December 2026 · Neelofar Tamboli, Zala Bhan, Anh Nguyen**

Seven slides, seven minutes, three speakers with an equal share. Each speaker has **2 minutes
20 seconds** and roughly **310–330 words**, which is a comfortable 140 words per minute with room to
breathe. Hand-off cues are written into the script so the transitions are not improvised.

Every number spoken here appears in `results/final_report.md` and traces to a committed result file.

---

## Slide outline

| # | Slide | Visual | Speaker | Time |
|---|---|---|---|---|
| 1 | The question | Title; one schematic of an acceptor site with a usage value, not a yes/no label | Neelofar | 0:00–0:45 |
| 2 | Labels: McSplicer on K562, and how much we trust them | **Figure 1** (replicate agreement + reliability by read support) | Neelofar | 0:45–1:40 |
| 3 | Setup: splits, target, and the leakage check | Split table; the three-way chr1/chr3 verification | Neelofar | 1:40–2:20 |
| 4 | How much context do you need? | **Figure 2** (Pearson vs context width) | Zala | 2:20–3:35 |
| 5 | Is it really the context? | **Figure 3** (full vs masked, retrained) | Zala | 3:35–4:40 |
| 6 | Pretrained models change the picture | **Figure 4** + **Figure 5** | Anh | 4:40–5:55 |
| 7 | What we did and did not establish | Limitations list; one-line conclusion | Anh | 5:55–7:00 |

**Backup slides** (do not present; hold for questions): Table 1 in full; Table 2; validation-versus-test
per run; the Spearman–Brown ceiling derivation; the two baseline fits.

---

## Script

### Neelofar — slides 1–3 (0:00–2:20, ~325 words)

**[Slide 1]**
Splice-site prediction is usually a yes-or-no question: is this position a splice site? We asked a
harder one. Given that a site *is* used, what fraction of transcripts actually use it? That number is
where alternative splicing lives, and it is the number we tried to predict from DNA sequence alone, in
the K562 cell line.

**[Slide 2]**
Our labels come from McSplicer, run on two replicates of ENCODE K562 RNA-seq. After quality control we
have 148,422 internal acceptor sites, each with a usage value between zero and one. We predict the mean
of the two replicates.

Before modelling anything, we asked how much we can trust those labels. On our held-out chromosomes
the two replicates correlate at 0.898. Reliability tracks read depth closely — it drops to 0.78 for
sites with fewer than five reads and rises to 0.93 above a hundred. Hold on to one number from this
slide: on sites of *intermediate* usage, replicate agreement is only 0.65. The labels are noisiest
exactly where the interesting biology is, and that shapes everything that follows.

**[Slide 3]**
Two design choices. First, the target is skewed — nearly a third of sites sit above 0.95 usage — so we
report every metric twice: over all sites, and over the alternative sites between 0.1 and 0.9.

Second, the split. We hold out chromosomes 1, 3, 5, 7 and 9, because those are the chromosomes SpliceAI
and Pangolin also held out. That lets us compare against pretrained models without handing them their
own training data. We verified this three ways: splits are assigned by chromosome in code; no chr1 or
chr3 row appears outside the test split in any prediction file; and we re-derived the reported metrics
from the raw predictions and matched them exactly.

Train is about ninety thousand sites, validation sixteen thousand, test forty-three thousand.

Zala will take it from here on how much sequence context this actually needs.

---

### Zala — slides 4–5 (2:20–4:40, ~325 words)

**[Slide 4]**
Thanks Neelofar. Our starting point is a local baseline: MaxEntScan score, GC content and k-mer counts
in a hundred base pairs around the site. Gradient boosting on those features reaches a Pearson of 0.31.
That is real signal, and it is the number to beat.

Then we widened the window, using SpliceAI's own sizes so our numbers line up with the published
comparison: 80, 400, 2,000 and 10,000 bases.

The gain is front-loaded. Going from 80 to 400 base pairs is worth 0.08 Pearson — our single largest
jump. That makes biological sense: 80 bases covers the AG and the polypyrimidine tract, while 400
reaches the branch point. From 400 to 2 kilobases adds another 0.03, to a Pearson of 0.45. And from
2 kilobases to 10, we gained nothing.

I want to be careful about that last claim. The 10 kb model trained for half as many epochs as the
2 kb model, because one 10 kb epoch costs about eleven times as much. So the honest statement is that
10 kb did not help *at our capacity and our budget* — not that distal sequence is uninformative.

**[Slide 5]**
That raised an obvious objection: maybe the wider models just have more parameters. So we retrained
models with their flanking sequence masked out — all-zero columns — keeping the architecture, the input
length and the parameter count identical. These are retrained models, not models masked at test time.

The clean result is here: a 400 base pair model allowed to see only 80 base pairs drops to 0.330 —
essentially identical to the real 80 base pair model at 0.333. Same capacity, less visible sequence,
and performance collapses to match. So it genuinely is the window width doing the work.

At 10 kilobases our two architectures disagreed about masking, and I will not over-read that: those
runs had not converged. Anh will show you what actually moved the needle.

---

### Anh — slides 6–7 (4:40–7:00, ~330 words)

**[Slide 6]**
Thanks Zala. Here is every model on one identical test set.

Our best network trained from scratch reaches 0.45. SpliceAI, straight off the shelf, with no exposure
to a single K562 label, reaches 0.56. Pangolin reaches 0.60. Both beat everything we built. That is the
honest headline of this project.

So we stopped competing with Pangolin and started from it. We fine-tuned its brain usage head on our
training chromosomes for five epochs. That gets us to **0.65 Pearson and an R² of 0.43** — our best
result by a wide margin.

One point of vocabulary, because the file names invite confusion. Pangolin ships three independently
trained weight files per head. We fine-tuned each one separately. Those are **three different
initialisations on one identical chromosome split** — they are *not* cross-validation folds. Their
spread is 0.009 Pearson, and averaging them buys about 0.01.

The most interesting result is on the right. Zero-shot Pangolin has an R² of about *minus one* on
alternative sites. It ranks sites correctly but predicts 0.75 where the truth averages 0.61 — it knows
the order, not the K562 scale. Fine-tuning moves that R² from minus 1.09 to minus 0.15. Mostly, we
taught it calibration.

**[Slide 7]**
What we did not establish. We ran one seed per configuration, so any difference under about 0.01
Pearson is noise to us. Epoch budgets were not held constant across widths. We never varied channel
width in a result we could verify. We did acceptors only, one cell line, and we did not get to
attribution — so we can say how *much* context helps, not *which* distant elements carry the signal.

And alternative sites remain unsolved: our best R² there is still negative, on labels whose own
replicate correlation is 0.65.

The one-line conclusion: sequence predicts usage, context helps up to about two kilobases, and for a
one-semester project, transfer from a pretrained splicing model was worth more than every architecture
change we tried combined.

---

## Delivery notes

- **Hard cut at slide 6.** It carries the headline; it must not be rushed. If you are running long,
  cut the backup detail on slide 3 (the split sizes), not slide 6.
- **Three numbers the audience should leave with:** 0.31 local baseline → 0.45 our best CNN → 0.65
  fine-tuned Pangolin. Say each one slowly.
- **Say "initialisations", never "folds".** If asked, the answer is: Pangolin publishes three weight
  files per head, we fine-tuned each, the data split is identical across all three.
- **If asked about 10 kb:** the budget was not matched, the model stopped improving at epoch 19 of 30,
  and SpliceAI gets 0.56 from the same window with roughly five times the parameters — so we read it as
  our capacity and budget, not the information in the window.
- **If asked about the negative R²:** R² is measured against the variance of whichever subset you are
  scoring, and the alternative subset has had most of its variance removed; a negative value means
  worse than predicting that subset's own mean.
- **If asked whether the fine-tuned result is contaminated:** chr1 and chr3 are clean and we verified it
  three ways. The caveat is that Pangolin's *original* training included our train and validation
  chromosomes, so the validation numbers are optimistic and the checkpoint was selected on data the
  trunk had seen. The test numbers are not affected.
