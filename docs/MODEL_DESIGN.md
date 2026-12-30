# Model design guide

What to check, read and watch when a model is designed or changed. Read it
before proposing an architecture, a loss, an input encoding or an ablation.

It records research and method, not designs. A design is a model version
under [`models/`](../models/README.md) (D-037, section 5); the decisions
are in [DECISIONS.md](DECISIONS.md). The protocol for ablations is open
(Q-013).

## 1. What a design is judged on

A design is effective when all seven can be answered with a measurement.
A design proposal says how each will be measured, or which it leaves out.

| # | Criterion | Question | Instrument here |
| --- | --- | --- | --- |
| 1 | Quality on the task | does it play well? | Elo from the arena and `rating` ([METHODOLOGY.md](METHODOLOGY.md) section 2) |
| 2 | Generalization | learned, or memorized? | frozen validation split of the recipe, probe set, leakage check (INV-8) |
| 3 | Compute efficiency | what does that quality cost? | budget card: parameters, FLOPs, latency, memory ([COMPUTE.md](COMPUTE.md) section 2) |
| 4 | Data efficiency | how many samples to get there? | curve of quality against samples seen; lot yield ([COMPUTE.md](COMPUTE.md) section 8) |
| 5 | Statistical reliability | real, or noise? | intervals, sample size, seeds ([METHODOLOGY.md](METHODOLOGY.md) sections 2 and 5) |
| 6 | Fair comparison | better than the baseline at equal budget? | factor diff and verdict ([MONITORING.md](MONITORING.md) section 4), INV-4 |
| 7 | Reproducibility | would a rerun give the number? | run record (INV-6) |

Two more are watched and do not decide: calibration and robustness (is
the confidence right; does it fall apart off the training distribution),
and training stability (does the loss blow up; how sensitive is it to
hyperparameters). Section 4 is mostly about the last.

**Gaps found on 2026-12-29** (read from the code and docs that day; a
dated record, [STATE.md](STATE.md) says what is true now). Missing for
criterion 1: the frozen opening suite, perpetual chase (D-020), a
round-robin fit and anchors. For 2: a probe set; no evaluation assets
exist. For 3: the FLOP counter, the benchmark harness, numeric tiers
(Q-002). For 4: the reference model that yield is measured with. For 5:
`sigma_game` is `UNVERIFIED`, seeds per configuration are open (Q-008),
and the rating simulation did not exercise correlation inside a pair
(D-027). For 6: no baseline, and the compare tool (monitoring step M3) is
not built. Criterion 7 is met (monitoring step M1).

## 2. Rules for an ablation

- **One declared factor per arm.** Everything else equal, checked by the
  factor diff ([MONITORING.md](MONITORING.md) section 4).
- **The control arm is boring.** It must be stable, cheap enough to rerun
  and have a known spread between seeds. Its spread over 3–5 seeds is
  measured before any arm is read against it: a difference smaller than
  that spread is not a finding ([METHODOLOGY.md](METHODOLOGY.md) section 5).
- **Nuisance hyperparameters are retuned per arm.** The learning rate that
  suits the control may not suit the arm; comparing both at the control's
  setting favours the control. The retuning runs count as tuning overhead
  on the budget card. (Tuning Playbook, section 6.)
- **Proxies do not carry claims.** Policy accuracy and loss are cheap and
  the Lc0 papers ablate on them, but here a proxy may choose only when its
  correlation with Elo in this project is reported with it
  ([METHODOLOGY.md](METHODOLOGY.md) section 6). Until Elo can be measured,
  an ablation read on proxies is exploratory.
- **Scale is a factor.** Results below come from models and data far
  larger than ours. That a technique helps at our size is `UNVERIFIED`
  until we measure it.

## 3. Prior art: board transformers for chess

Read 2026-12-29 through a fetching agent. Items marked `UNVERIFIED` came
from a model-written summary of the page, not the page's own text.

**Shared design** (Monroe et al. 2024; Lc0 blog 2024):

- one token per square, board flipped to the side to move; per token the
  piece as a one-hot for the current and 7 past positions, plus rule
  counters and a repetition flag;
- encoder only; post-LN with DeepNorm initialization; Mish activation;
- policy head: each token gives a "from" query and a "to" key, the move
  logits are their scaled dot products, illegal moves masked before the
  softmax;
- value head: a small projection per token, flattened, to win/draw/loss;
- trained supervised on a fixed set of self-play games; Nadam, gradient
  clip 10, averaged final checkpoints.

**Sizes.** CF-6M: 8 layers, width 256, 8 heads, feed-forward 256, 6 M
parameters; batch 2048 on one A100. BT4 (Lc0 blog): 15 layers, width
1024, feed-forward 1536, 32 heads, 191 M parameters, 7.6 GFLOP per
evaluation. Their smallest ablation model ran 1.4 M steps at batch 2048,
about 4 days on an A100 (Chessformer 2026, appendix A.2) — beyond our whole budget
([COMPUTE.md](COMPUTE.md) section 4).

**Findings that bear on our choices:**

| Finding | Source |
| --- | --- |
| How position enters attention matters most: on CF-6M, relative encoding (Shaw et al.) beats a learned absolute embedding by 1.83 points of policy accuracy; doubling the model gives about 1.5 | Monroe 2024 |
| Absolute → relative bias → geometric attention bias (GAB, 4 M): +40, then +83 ± 18 Elo over absolute, at 3.7–4.0 M parameters. The paper's name is *geometric*; this file said *generated* until 2026-12-30. The relative bias is one number per offset between two squares, 15 × 15 per head. Searchless, 200 games between each pair of agents, BayesElo, one training run per arm; the interval of the 43 Elo between GAB-4M and the relative bias is not given | Chessformer 2026, table 5, section 5.2, appendix C |
| History: no past positions 54.0% move-matching, 7 past positions 55.4%, 31 the same, each ± 0.1, on human moves at 5 M parameters | Chessformer 2026, table 8 |
| Feed-forward expansion from 1× to 4× gains little; gains from head depth stop near 8 | Lc0 blog |
| Mixture of experts and gated units: no gain | Monroe 2024 appendix C; Lc0 blog |
| Most attention heads track how one piece type moves and barely change between positions | Monroe 2024; Lc0 blog |
| A policy net's activations on the squares of future moves are causally important; a probe predicts the best move two turns ahead | Jenner 2024 (abstract) |

**What does not carry over to xiangqi.** GAB and smolgen end in a 64 × 64
output; ours would be 90 × 90. There is no promotion, castling or en
passant. Pieces are confined (palace, river) and the cannon captures over
a screen, so which squares interact is not chess's. Flipping the board to
the side to move makes the `color-swap` augmentation a no-op, which is
why the augmented arm of the baseline pair is the mirror alone (D-030).

**Inputs from the rules, and outputs used only in training.** Read
2026-12-30 through fetching agents; `UNVERIFIED` as above. None of it is
at our size or on our data. It is what H-014 to H-017 are argued from.

| Finding | Source |
| --- | --- |
| Xiangqi, no search, one token per point: beside the pieces, the input holds for each point and piece type whether such a piece can move there, for both sides. Pieces alone took 7 hours of training to win 20% against their baseline, with the mover's planes 5 hours; the opponent's planes gave more. Curves only: no interval, no number of games, no model size | Lin 2024, figure 3 |
| The same paper reports no mirroring, no history input and no handling of repetition or chase | Lin 2024 (not found in the page) |
| A relative bias gave no gain where the target was human moves: 54.6 ± 0.1% of moves matched against 54.7 ± 0.1% for absolute positions, at 4.6 M parameters. It gained where the target was strength (the +40 Elo above) | Chessformer 2026, table 7 |
| The ladder of position encodings, each added to the attention logits before the softmax. A table per head and layer of one learned number per pair of squares: "as if 50% larger with a negligible loss in throughput". Smolgen, which generates that table from the position: again "as if 50% larger", for 10% of throughput. Neither has an Elo figure of its own; rotary embeddings were not tried | Lc0 blog, read in full |
| Smolgen and GAB are one idea: project each token to a few numbers, flatten the board, one or two dense layers to a vector per head, then one projection shared by the whole model from that vector to the 64 × 64 biases. The last step mixes a fixed set of bias templates by the position | Lc0 blog; Chessformer 2026, section 3.2 |
| The reason given for generating the bias: how a piece moves is a useful relation only while that piece is on the board | Chessformer 2026, section 3.2 |
| The smaller GAB model equals absolute positions in strength at 62% of the FLOPs: −4 ± 18 Elo at 131 M FLOPs and 2.51 M parameters against 210 M and 3.67 M. GAB-4M costs 228 M FLOPs, 9% more than the static arms. The paper's words: on par "at around 60% the parameter count and computation" | Chessformer 2026, table 5 and section 5.3 |
| Shaw's encoding, three learned vectors per ordered pair of squares, beat both the absolute embedding and a relative bias on CF-6M; the authors' later paper uses GAB instead and does not compare the two | Monroe 2024, sections II-B and IV-C; Chessformer 2026 |
| Other encodings: tokens from the FEN string with rotary positions (Ruoss 2024) are criticized as forcing a line onto a board; no source compares them with square tokens, and none uses a token per piece | Chessformer 2026, section 2, for the criticism; the rest is what a search on 2026-12-30 did not find |
| Chessformer trains two outputs only, policy and value: it is no evidence on outputs used only in training | Chessformer 2026, section 3.3 |
| Go, self-play with search: without a second policy output trained on the opponent's reply (weight 0.15, never used in play), training took 1.30 times as long to reach the same Elo; without the ownership and score outputs, 1.65 times. The author calls the factors approximate, from runs of about 2 days | Wu 2019, table 2 and section 3.4 |
| Stockfish 18 added inputs for threats between pieces to its NNUE. The gain of those inputs alone is not published: a developer's forum post says +15 Elo on ARM and none on x86, and another developer found none in his engine | Stockfish 18 notes; TalkChess, not opened beyond search snippets, `UNVERIFIED` |

**Attention heads and activations.** Read 2026-12-30 through fetching
agents, except Vaswani 2017 and Gundlach 2025, whose text was read from the
PDF. H-019 to H-022 are argued from it. `h × d` is heads by depth. "Head" here
is an attention head: none of the chess sources compares designs of the policy or value
output with numbers.

| Finding | Source |
| --- | --- |
| Number of heads at constant compute, translation, width 512, BLEU: 1 × 512 24.9; 4 × 128 25.5; 8 × 64 25.8; 16 × 32 25.8; 32 × 16 25.4. No spread between runs given | Vaswani 2017, table 3, rows A |
| The same, T5 base, width 768, log-perplexity (lower is better): 6 × 128 1.695; 12 × 64 1.678; 24 × 32 1.669; 48 × 16 1.682. FLOPs equal, but the time of a step grows from 0.14 to 0.21 s | Shazeer 2020b, table 1 |
| Heads that are mixed before and after the softmax ("talking heads"), same models: 1.659, 1.641, 1.624, 1.603. The gain grows with the number of heads and does not turn back at 48. At 24 heads: 19% more multiplications in attention, 29% more time per step | Shazeer 2020b, table 1 |
| BERT-Large, width 1024: 8, 16 and 32 heads give 90.89, 90.61 and 90.45 F1 on SQuAD. The reason argued: a head of depth below the number of tokens cannot form every attention pattern | Bhojanapalli 2020, table 1, theorem 1 |
| After training, most heads can be removed at little cost: 20% of them in a translation model, 40% in BERT. The paper prunes trained models; it does not train with fewer heads | Michel 2019, section 4.2 |
| Chess: "our models do best with small head depths. With smolgen enabled, we found improvement up to a head depth of 8". BT3 and BT4 still use depth 32, because many heads slow training. No numbers; no chess source varies the number of heads in an ablation | Lc0 blog |
| Heads keep to one piece's way of moving even when that piece has left the board | Monroe 2024, section V |
| Activations without a gate, T5 base, log-perplexity: ReLU 1.677, GELU 1.679, Swish 1.683. With a gate, at equal parameters and compute: GEGLU 1.633, SwiGLU 1.636, ReGLU 1.645. Short runs differ by about 0.005 between seeds (four runs) | Shazeer 2020a, table 1 |
| The same in another code base: ReLU 1.838, GELU 1.838, Swish 1.847; GEGLU 1.792, SwiGLU 1.789 | Narang 2021, table 1 |
| At 3.6 M parameters, near our size, SwiGLU reaches the same loss with 1.17 times less compute than GELU, learning rate tuned for both; no number of seeds given | Gundlach 2025, appendix K |
| Chess: a gated layer "slightly degraded quality at constant model FLOPS"; "did not noticeably improve performance", suspected because "chess transformers do not rely much on the FFN sublayer". No numbers | Monroe 2024, appendix C; Lc0 blog |
| Chess models use Mish. No source compares it with GELU or ReLU | Lc0 blog; Monroe 2024, appendix A.2 |
| Squared ReLU is called the most effective single change of the Primer search. Its gain alone is shown only in figures, not read | So 2021, section 3 |

What this says for the control, 4 × 32 at width 128: its depth is that of
the large Lc0 models, its number of heads is not. Width 128 cannot have
both; more heads at depth 32 need a wider attention layer, paid for
elsewhere. Six heads of depth 32 cost exactly what the control costs if
the feed-forward layer shrinks from 256 to 83. That is a question about
where to spend FLOPs, not about heads alone, and is left out for now.

## 4. Diagnostics: what to watch when something changes

Candidates, not yet metrics: one enters the catalog of
[MONITORING.md](MONITORING.md) section 3 when it is built, and always-on
logging stays under 2% of run time. All of them read a **fixed probe
batch** (a few hundred frozen positions) through forward hooks every N
steps or at checkpoints, so the training step itself is untouched.

Cost: **F** free from parameters and optimizer state · **H** forward hook
on the probe batch · **O** offline at a checkpoint · **X** extra
forward-backward passes.

| When you change | Watch | Cost | Source, and how far it was checked |
| --- | --- | --- | --- |
| anything | spread of the final metrics over 3–5 seeds of the control | reruns | Tuning Playbook (read) |
| norm placement, an added norm, initialization | gradient norm per layer at step 0, query/key apart from value/MLP; RMS of the residual stream by depth | H | Xiong 2020, Noci 2022 (abstracts) |
| learning rate, weight decay, warmup | per layer: `‖Δw‖/‖w‖` taken around the optimizer step, and the angle turned per step against `sqrt(2ηλ(1−β1)/(1+β1))` | F | Kosson 2023 (paper, table 1); Kosson 2024 (abstract) |
| position encoding | per head: attention entropy (maximum `ln 90`) and mean attention distance on the board; loss split by move distance | H | Zhai 2023 (abstract); distance metric from Dosovitskiy 2020, `UNVERIFIED` |
| depth, width | policy and value read from every layer through the output heads (logit lens); loss with one block skipped; mean cosine between tokens and effective rank per layer | O | Belrose 2023, Dong 2021, Roy & Vetterli 2007 — all `UNVERIFIED` |
| activation, feed-forward size | dormant fraction: `s_i = E|h_i| / mean_k E|h_k|`, dormant if `s_i ≤ τ`; `‖f(x)‖/‖x‖` per block | H | Sokar 2023 (paper, definition 3.1) |
| loss, output heads | value calibration (predicted against realized result, Brier score); loss by phase, piece count, in check | O | Guo 2017, `UNVERIFIED` |
| what the model knows | linear probes on labels the rules engine gives for free: in check, attacked squares, legal-move count, material | O | Jenner 2024 (abstract); McGrath 2022, `UNVERIFIED` |

Known to mislead: CKA (sensitive to outliers; can be changed without
changing behaviour — Davari 2022, abstract); cosine and anisotropy
measures (a few large dimensions dominate, `UNVERIFIED`); the raw logit
lens in early layers (`UNVERIFIED`); the sharpness thresholds `2/η` and
`38/η`, which hold for full-batch training only (Cohen 2021, 2022); the
"update ratio near 1e-3" rule, written for SGD (the number itself is
`UNVERIFIED`); head ablation, where redundant heads hide each other
(`UNVERIFIED`).

## 5. From a design to a model version

A design becomes a folder, `models/<name>/<version>/`, with its own code,
metadata and README (D-037; contract in
[models/README.md](../models/README.md)). The README states the base, the
reasons and, before any result, what the change is expected to do. This
file holds the research a design draws on; the version's README holds the
design.

The control, decided by the owner on 2026-12-29 (D-030 to D-036), is
[`board-transformer/1.0.0`](../models/board-transformer/1.0.0/README.md):
its specification, block diagram, estimated size and predictions are
there and are not repeated here. Each technique of section 3 is a later
version with the control as its base, one change at a time. How ablations
are read is open (Q-013).

## 6. Sources

Read 2026-12-29.

| Short name | Source |
| --- | --- |
| Monroe 2024 | <https://arxiv.org/abs/2409.12272> |
| Chessformer 2026 | <https://arxiv.org/html/2605.19091>; tables 5, 7 and 8, sections 2 and 5.2 and appendices A.2 and C read on 2026-12-30 in the text of <https://arxiv.org/pdf/2605.19091> (v1), extracted with `pdftotext -layout` |
| Lc0 blog | <https://draft.lczero.org/blog/2024/02/transformer-progress> |
| Jenner 2024 | <https://arxiv.org/abs/2406.00877> |
| Lin 2024 | <https://arxiv.org/html/2410.04865v1>, read 2026-12-30 |
| Ruoss 2024 | <https://arxiv.org/html/2402.04494v2>, read in part 2026-12-30 |
| Wu 2019 | <https://ar5iv.labs.arxiv.org/html/1902.10565>, read 2026-12-30 |
| Stockfish 18 notes; TalkChess | <https://stockfishchess.org/blog/2026/stockfish-18/>, <https://talkchess.com/viewtopic.php?p=988685>, search snippets 2026-12-30 |
| Vaswani 2017 | <https://arxiv.org/pdf/1706.03762>, read 2026-12-30 |
| Shazeer 2020a (GLU), 2020b (talking heads) | <https://ar5iv.labs.arxiv.org/html/2002.05202>, <https://ar5iv.labs.arxiv.org/html/2003.02436>, read 2026-12-30 |
| Bhojanapalli 2020; Michel 2019 | <https://ar5iv.labs.arxiv.org/html/2002.07028>, <https://ar5iv.labs.arxiv.org/html/1905.10650>, read 2026-12-30 |
| Narang 2021; So 2021 | <https://ar5iv.labs.arxiv.org/html/2102.11972>, <https://ar5iv.labs.arxiv.org/html/2109.08668>, read in part 2026-12-30 |
| Gundlach 2025 | <https://arxiv.org/pdf/2511.21622>, appendix K, read 2026-12-30 |
| Tuning Playbook | <https://github.com/google-research/tuning_playbook> |
| Xiong 2020 | <https://arxiv.org/abs/2002.04745> |
| Noci 2022 | <https://arxiv.org/abs/2206.03126> |
| Kosson 2023, 2024 | <https://arxiv.org/abs/2305.17212>, <https://arxiv.org/abs/2410.23922> |
| Zhai 2023 | <https://arxiv.org/abs/2303.06296> |
| Sokar 2023 | <https://arxiv.org/abs/2302.12902> |
| Davari 2022 | <https://arxiv.org/abs/2210.16156> |
| Cohen 2021, 2022 | <https://arxiv.org/abs/2103.00065>, <https://arxiv.org/abs/2207.14484> |
| not opened, cited from memory | Dosovitskiy 2020 (2010.11929), Belrose 2023 (2303.08112), Dong 2021 (2103.03404), Guo 2017 (1706.04599), McGrath 2022 (2111.09259) |
