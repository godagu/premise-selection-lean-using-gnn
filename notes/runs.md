# Training runs

All runs: LeanDojo Benchmark 4, `novel_premises`, cache `cache/novel_premises_full`
(vocab 11,513; train 340,400 pairs / 148,270 states; val 9,478 pairs / 3,875 states).
Run on the big machine (RTX 4070) from `~/gnn_repo`, venv `~/venv`, logs and checkpoints in `runs/`.

Shared settings unless the table says otherwise: dim 64, 3 R-GCN layers, dropout 0.1, batch 32, AdamW lr 3e-4,
weight decay 1e-4, constant lr, seed 42, max 25 epochs, early stopping on MRR with patience 5,
retrieval tracked every epoch on a fixed set of 1,000 val states (2,515 pairs).

Base command:
```
python -m gnn.train --cache cache/novel_premises_full --epochs 25 --patience 5 \
    --benchmark ~/data/leandojo_benchmark_4 --split novel_premises --output runs/<name>.pt <extra flags>
```

## Runs

| run | commit | extra flags (vs. base command) | what it tests | best epoch | MRR on 1,000 states |
|---|---|---|---|---|---|
| v1 `novel_premises_full` | before git (web-chat code) | dim 64, batch 32, unshuffled val, in-batch negatives | first full run | 13 (stopped by hand) | – |
| v2 `full_v2` | bba5505 | none | baseline: in-batch negatives only | 14 (stopped at 19) | 0.076 |
| v3 `full_v3` | c517d63 | `--in-file-negatives 1 --random-negatives 2` | hard negatives (ReProver-style) | 24 | 0.094 |
| v4 `full_v4` | 6f29ce2 | `--in-file-negatives 1 --random-negatives 1 --seen-negatives 1` | one random negative from training premises instead | 25 (still improving) | 0.104 |
| v5 `full_v5_l0` | 454f42e | v4 flags + `--layers 0` | ablation: no message passing (does structure help?) | 21 (ran all 25) | 0.076 |
| v6 `full_v6_d128` | 84bf5af | v4 flags + `--dim 128` (4.76 M params) | bigger model | 16 (stopped by hand after 20) | 0.111 |
| v7 `full_v7_cos40` | 84bf5af | v4 flags + `--epochs 40 --patience 8 --lr-schedule cosine` | longer training with lr decay | 13 (early stop at 21) | 0.096 |
| v8 `full_v8_text` | 93d2e3d | v4 flags + `--encoder text` (byte Transformer, 1.40 M params) | GNN vs text encoder | 8 (early stop at 13; ~55-60 min/epoch, 5.6 GB) | 0.076 |
| v4 seeds 43, 44 `full_v4_s43`, `full_v4_s44` | 2a5dd45 | v4 flags + `--seed 43` / `--seed 44` (supervisor, 2026-12-04) | seed noise of the main GNN result; GNN epoch time | started 2026-12-09, run one after another, test eval after each | |

Commits for v2-v5 are from git history (the code was pushed and pulled right before each run). From the next push
on, every checkpoint stores `git_commit` and all `args` itself, and the log prints them at the top.

## Full validation results (all 9,478 val pairs, `gnn.evaluate`)

Candidates: premises from transitively imported files + earlier premises of the same file (~58,800 per pair).
Filtered ranking, ties count half, metrics per (step, premise) pair.

| method | R@1 | R@10 | R@100 | MRR | median rank | seen: MRR | unseen: MRR |
|---|---|---|---|---|---|---|---|
| BM25, symbol tokens | 2.5% | 11.1% | 27.8% | 0.055 | 1,374 | 0.027 | 0.132 |
| BM25, all tokens | 4.1% | 14.9% | 33.7% | 0.078 | 485 | 0.035 | 0.193 |
| v1 (epoch 13) | 3.7% | 12.5% | 31.2% | 0.066 | 434 | 0.041 | 0.136 |
| v2 | 4.0% | 12.9% | 32.4% | 0.071 | 428 | 0.044 | 0.141 |
| v3 | 4.4% | 17.7% | 43.1% | 0.090 | 166 | 0.082 | 0.112 |
| v4 | 4.9% | 18.1% | 43.9% | 0.094 | 153 | 0.084 | 0.121 |
| v5 (no message passing) | 3.8% | 15.3% | 38.6% | 0.078 | 230 | 0.068 | 0.104 |
| v6 | 5.1% | 20.0% | 46.9% | 0.102 | 121 | 0.091 | 0.130 |

Seen = the premise occurs in a training pair (6,912 val pairs); unseen = it does not (2,566 val pairs).
Checkpoints were selected on 1,000 of these val states, so val numbers are slightly optimistic;
final numbers come from the test set, evaluated once at the end.

### LeanDojo-style metrics (per proof step, as in ReProver's evaluate.py; `--metrics leandojo`)

3,906 val steps, 2.24 gold premises per step. R@k = share of the step's gold premises in the top k; MRR = 1 / rank
of the first gold premise, 0 below rank 100. Comparable in definition to the LeanDojo paper (which reports test).

| method | R@1 | R@10 | MRR |
|---|---|---|---|
| BM25, symbol tokens | 3.82% | 13.61% | 0.108 |
| BM25, all tokens | 5.72% | 18.95% | 0.154 |
| v5 (no message passing) | 4.93% | 18.69% | 0.144 |
| v4 | 6.18% | 21.31% | 0.174 |
| v6 | 6.55% | 23.13% | 0.187 |
| *LeanDojo paper, BM25 (Lean 3, novel_premises, test)* | *5.9%* | *15.5%* | *0.14* |
| *LeanDojo paper, ReProver (Lean 3, novel_premises, test)* | *9.1%* | *27.6%* | *0.24* |

Encoding all 179,842 premises (+ states), GPU shared with v8 training: ~475 s for v4 and v6, 22 s for v5.
ALONE on the GPU (final evals): v4 12.4 s, v6 12.3 s, v5 1.9 s, text v8 16.7 s. So the 475 s was GPU contention;
inference cost of GNN and text is similar. The per-edge-type loop still makes v4 ~6x slower than v5.

Finding: v5 (learned bag of symbols) = BM25 (per-pair MRR 0.078 both); message passing (v4) adds +21% MRR on full
val and lifts the model above BM25, on seen (+24%) and unseen (+16%) premises.

## Findings so far
- Hard negatives: MRR 0.071 -> 0.094, median rank 428 -> 153 (v2 -> v4). Cost: worse on unseen premises (0.141 -> 0.121).
- The seen negative (v4) beats a second random one (v3) in 24 of 25 epochs, about +7% MRR over the last 10 epochs.
- Structure (v4 vs v5, best epochs on 1,000 states): MRR 0.104 vs 0.076 (+35%), R@1 5.8% vs 3.5%, median rank 150 vs 254.
  The no-structure model is better on unseen premises only in epochs 1-6; averaged over the last 10 epochs v4 is
  better there too (0.120 vs 0.107).
- Structure alone (v2: message passing, easy negatives) and hard negatives alone (v5: no message passing) reach the
  same MRR (0.076); only the combination (v4) goes beyond it.
- Skip readout (`--skip-readout`), small cache (3,000 theorems), v4 negatives, 8 epochs, 2 seeds: MRR +15% with seed 42,
  -6% with seed 7; seed-to-seed spread of the plain v4 settings alone is about 20%. No evidence it helps; not run on
  full data.
- v4 beats BM25 overall (MRR +20%, median rank 153 vs 485) and on seen premises (MRR 2.4x), but BM25 stays clearly
  better on unseen premises (0.193 vs 0.121).

## v8 (text) vs GNN

Best MRR on the 1,000 fixed val states: text 0.076 (epoch 8) = v5 GNN without message passing 0.076 (~ BM25 level)
< v4 GNN 0.104 (+36%) < v6 0.111. Text overfits early: val loss 1.77 (ep 4) -> 1.93 (ep 13), unseen MRR 0.096 (ep 2)
-> 0.073 (ep 13). At equal epochs the GNN is ahead from epoch 3 on every metric (text led R@100 / median only until
epoch ~6). Cost: ~55-60 min per text epoch, 5.6 GB peak GPU memory.
Threat to validity: text ran with the GNN's lr (3e-4, constant, no warmup).

Full val, v8: R@1 3.1%, R@10 13.2%, R@100 36.0%, MRR 0.066, median 253, seen 0.059, unseen 0.084;
LeanDojo-style 3.44% / 15.04% / 0.119.

Pending on the big machine: v4 seed 43 (also gives GNN epoch times), clean training-time measurement.

## TEST set (novel_premises, evaluated once, best-MRR checkpoints)

Per pair (our protocol):

| method | R@1 | R@10 | R@100 | MRR | median rank | seen: MRR | unseen: MRR |
|---|---|---|---|---|---|---|---|
| BM25, symbol tokens | 2.0% | 9.7% | 25.8% | 0.048 | 2,916 | 0.020 | 0.132 |
| BM25, all tokens | 3.6% | 12.6% | 29.9% | 0.068 | 841 | 0.029 | 0.189 |
| v8 text Transformer (1.40 M) | 2.7% | 13.1% | 38.9% | 0.064 | 212 | 0.057 | 0.083 |
| v5 GNN, no message passing | 3.4% | 14.6% | 37.8% | 0.072 | 256 | 0.061 | 0.108 |
| v4 GNN (1.56 M) | 4.4% | 18.4% | 44.6% | 0.092 | 152 | 0.080 | 0.127 |
| v6 GNN dim 128 (4.76 M) | 5.3% | 19.4% | 46.2% | 0.101 | 130 | 0.092 | 0.130 |

LeanDojo-style (per step):

| method | R@1 | R@10 | MRR |
|---|---|---|---|
| BM25, symbol tokens | 3.18% | 13.49% | 0.104 |
| BM25, all tokens | 5.76% | 17.98% | 0.152 |
| v8 text | 3.33% | 15.13% | 0.120 |
| v5 | 4.48% | 17.77% | 0.145 |
| v4 | 6.19% | 22.22% | 0.180 |
| v6 | 7.09% | 23.89% | 0.200 |
| *ReProver, LeanDojo Benchmark 4 (paper, Table B; mathlib4 3ce43c1, Oct 2023)* | *9.8%* | *32.1%* | *0.24* |

Test agrees with val in all rankings. GNN v4 vs same-size text: MRR +44%. Message passing (v5 -> v4): +28%.
v6 reaches 83% of ReProver's MRR and 74% of its R@10 (different mathlib versions; small protocol differences).

## v4 seeds 43, 44 (supervisor, 2026-12-04; started 2026-12-09)

GNN epoch time, measured ALONE on the GPU (commit 2a5dd45): train 10.5-10.6 min per epoch, peak GPU memory 0.08 GB
(text v8: 55-62 min, 5.57 GB -> GNN ~5.5x faster, ~70x less memory). 25 epochs incl. retrieval eval ~5 h per seed.

Best MRR on the 1,000 fixed val states: seed 42 (original v4) 0.104 (ep 25); seed 43 0.093 (ep 23); seed 44 0.097
(ep 25, still improving, like seed 42). Mean 0.098 +- 0.005 (sample sd); seed 42 ~6% above the mean.

CAUTION: the loop's eval used runs/full_v4_s{S}.pt = best VAL-LOSS checkpoint (s43: epoch 20, test MRR 0.088). Not
comparable: all other test numbers use *_best_mrr.pt. Re-evaluated with full_v4_s{S}_best_mrr.pt (2026-12-11):

TEST, best-MRR checkpoints (per pair; LeanDojo-style per step):

| seed | ckpt epoch | R@1 | R@10 | R@100 | MRR | median | unseen MRR | LD R@1 | LD R@10 | LD MRR |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 25 | 4.4% | 18.4% | 44.6% | 0.092 | 152 | 0.127 | 6.19% | 22.22% | 0.180 |
| 43 | 23 | 4.2% | 17.6% | 42.6% | 0.086 | 174 | 0.114 | 5.52% | 21.08% | 0.172 |
| 44 | 25 | 4.2% | 17.8% | 42.7% | 0.088 | 168 | 0.126 | 5.88% | 21.98% | 0.176 |
| mean +- sd | | 4.3 +- 0.1% | 17.9 +- 0.4% | 43.3 +- 1.1% | 0.089 +- 0.003 | 165 +- 11 | 0.122 +- 0.007 | 5.86 +- 0.34% | 21.76 +- 0.60% | 0.176 +- 0.004 |

With the 3-seed mean: v4 vs text (0.064) +39% (was +44% with seed 42 only); v4 vs v5 (0.072) +23% (was +28%);
v6 (0.101, 1 seed) vs v4 mean +14%, ~4 sd of the v4 seed spread, so the size gain looks real but small.
v4 LD MRR 0.176 = 73% of ReProver (0.24). Seed spread (sd 0.003 MRR, ~3.5%) is far smaller than the GNN-vs-text gap.

## Running example: Nat.Coprime.coprime_dvd_left (val), gnn/example_ranks.py (2026-12-16)

Per-pair filtered rank of the gold premise among 6,682 accessible premises (file in Batteries; median over val ~58k):

| step | gold | BM25 sym | BM25 all | text v8 | v5 no MP | v4 GNN (s42) |
|---|---|---|---|---|---|---|
| 1 apply eq_one_of_dvd_one | Nat.eq_one_of_dvd_one (seen) | 279.5 | 50 | 20 | 239 | 46 |
| 2 rw [Coprime] at H2 | Nat.Coprime (seen) | 655.5 | 446.5 | 24 | 303.5 | 172 |
| 3 have := ...of_dvd_left | Nat.gcd_dvd_gcd_of_dvd_left (unseen) | 954.5 | 20.5 | 17 | 5.5 | 9 |

Anecdote only: text wins steps 1-2 here although GNN wins on average. GNN step-1 top 5 all Coprime lemmas; step-2 top 5
gcd lemmas (H2 : k.Coprime n is only a text bag in the graph). Encoding times: v4 13.4 s, v5 2.0 s, v8 16.8 s.

v4 seen / unseen test MRR per seed (eval_v4_s4{3,4}_best_mrr.log, 2026-12-16): seed 42 0.080 / 0.127, seed 43 0.078 / 0.114,
seed 44 0.076 / 0.126 -> seen 0.078 +- 0.002, unseen 0.122 +- 0.007 (sample sd). Test: 10,914 pairs (8,252 seen, 2,662 unseen).

## Per-pair comparison GNN v4 (s42) vs TEXT v8 on VAL (gnn/pick_examples.py, 2026-12-16)

9,478 val pairs: GNN ranks the gold premise better in 55.6%, text in 43.3%, ties 1.1%; median rank ratio text/GNN = 1.38.
Seen pairs: GNN better in 56.2% of 6,912; unseen: 53.9% of 2,566. So the MRR gap (+39..44%) comes from a modest,
consistent edge on most pairs, not from a few huge wins. Candidate examples (short single-premise states):
- WithTop.mul_eq_top_iff, gold WithTop.mul_def (unseen): GNN 2, no-MP 442, text 1360, BM25 all 26 -> message passing matters
- trop_sum, gold Multiset.trop_sum (unseen): GNN 1, no-MP 379, text 619, BM25 1
- ByteArray.append_data, gold ByteArray.append_eq (unseen): text 2, GNN 3203, no-MP 139
- glued_cover_cocycle (snd/fst): BM25 1, text 4/7, GNN 463/275
- typical: CharP.neg_one_ne_one, gold Nat.le_of_dvd: GNN 60, text 77, BM25 all 423, sym 18248
- typical: discrim_lt_zero_of_neg, gold neg_mul: GNN 4, no-MP 2.5, text 6, BM25 all 976

## Big machine specs and per-epoch validation MRR (pasted 2026-12-21)

NVIDIA GeForce RTX 4070 (12,282 MiB), AMD Ryzen 5 8400F 6-core, 30 GiB RAM, torch 2.5.1+cu121 (CUDA 12.1).
Parameters from logs: v4 seeds 1,558,977; v6 4,756,353; v7 1,558,977; v8 text 1,403,393. v2-v5 logs predate the
"parameters:" line; v5 (0 layers) computed from the code: 739,008 embeddings + 12,352 readout + 8,320 heads + 1 = 759,681.
MRR on the 1,000 fixed val states per epoch:
v4 (GNN): .0382 .0568 .0653 .0692 .0712 .0757 .0831 .0814 .0850 .0865 .0893 .0879 .0918 .0946 .0917 .0924 .0933 .0952
          .0947 .0982 .0965 .0985 .0983 .1016 .1035
v8 (text): .0411 .0519 .0539 .0610 .0619 .0645 .0611 .0762 .0639 .0748 .0759 .0691 .0662 (early stop after 13)
v8 train time per epoch (min): 61.8 60.3 60.3 60.4 57.7 55.9 55.2 56.5 55.2 55.2 55.2 55.2 55.2

## Parser cost (measured 2026-12-21, laptop AMD Ryzen 5 PRO 8640HS, one process)

Graph building only (`premise_graph` / `state_graph` of gnn/build_cache.py), no featurization or saving:
- 180,973 corpus premises -> 179,842 graphs: 41.1 s (0.23 ms each)
- distinct annotated states: train 158,013 in 71.5 s, val 4,129 in 2.1 s, test 4,346 in 2.4 s (~0.5 ms each)
- total ~2 min; negligible next to training (10.5 min per GNN epoch).
- Big machine (Ryzen 5 8400F), premises only: 180,973 -> 179,842 graphs in 39.7 s. States could not be timed there
  (no raw split files on that machine, only the cache).

## v5 (no message passing) seeds 43, 44 (2026-12-31, commit 990a558, alone on the GPU)

Train time 0.8-0.9 min per epoch (v4: 10.5 min), peak GPU memory 0.04 GB; both ran all 25 epochs (~23 min per run
incl. eval). Best MRR on the 1,000 val states: s42 0.076 (ep 21), s43 0.0738 (ep 25), s44 0.0769 (ep 24) -> 0.076 +- 0.002.

TEST, per pair: s43 R@1 3.5 R@10 14.3 R@100 37.7 MRR 0.073 median 238, seen 0.064 unseen 0.103;
                s44 R@1 3.4 R@10 14.8 R@100 38.3 MRR 0.075 median 258, seen 0.065 unseen 0.109.
TEST, per step: s43 4.21 / 17.29 / 0.142; s44 4.24 / 17.95 / 0.144.
3 seeds (42-44, sample sd): R@1 3.4 +- 0.1, R@10 14.6 +- 0.3, R@100 37.9 +- 0.3, MRR 0.073 +- 0.002, median 251 +- 11,
seen 0.063 +- 0.002, unseen 0.107 +- 0.003; per step 4.31 +- 0.15 / 17.67 +- 0.34 / 0.144 +- 0.002.
Message passing (v4 0.089) vs v5 0.073: +21% MRR (was +23% with seed 42 only).

## Extra seeds: v3 and v2 (2027-01-01)

Validation MRR (1,000 states, best epoch): v3 s43 0.0941 (ep 25), s44 0.0940 (ep 17) -> with s42 0.094: 0.094 +- <0.001.
v4 for comparison: 0.104 / 0.093 / 0.097 = 0.098 +- 0.006, so v3 vs v4 is within seed spread.
v2 s43 0.0742 (ep 22); s42 0.076; s44 lost to a power cut after 03:07, restarted 12:27 with --resume (2c86ace).

Test, per pair (R@1 / R@10 / R@100 / MRR / median; seen MRR, unseen MRR):
- v3 s43: 4.4 / 17.5 / 43.5 / 0.088 / 162; 0.080, 0.116
- v3 s44: 3.8 / 17.1 / 42.4 / 0.084 / 172; 0.072, 0.122
- v2 s43: 3.1 / 12.0 / 32.7 / 0.063 / 426; 0.041, 0.130
Per step (R@1 / R@10 / MRR): v3 s43 5.88 / 20.82 / 0.173; v3 s44 5.22 / 20.70 / 0.166; v2 s43 4.72 / 16.01 / 0.134.
v2 per epoch 10.2 min train time (same as v4, not faster despite 4x fewer premise columns).
- v2 s44 (after restart with --resume): best val MRR 0.0758 (ep 19, early stop). Test per pair 3.4 / 12.5 / 32.3 / 0.066 / 415; seen 0.040, unseen 0.149. Per step 5.37 / 16.70 / 0.142.
  v2 over 3 seeds (val): 0.076 / 0.074 / 0.076 = 0.075 +- 0.001. Batch A finished 2027-01-01 16:45.
