# Glossary

Shared vocabulary. Add a term the first time it causes confusion.

## Xiangqi

| Term | Meaning |
| --- | --- |
| Xiangqi | Chinese chess ("cờ tướng"). 9 files × 10 ranks, pieces sit on intersections, 90 points. Red moves first. |
| Pieces | General (King), Advisor, Elephant, Horse, Chariot (Rook), Cannon, Soldier (Pawn). 16 per side. |
| Palace | The 3×3 area each General and its Advisors are confined to. |
| River | The gap between ranks 5 and 6. Elephants cannot cross; Soldiers gain sideways moves after crossing. |
| Flying general | The two Generals may never face each other on an open file. |
| Ply | One move by one side. "Move" in this repo means one ply unless stated otherwise. |
| FEN | Text encoding of a position. Xiangqi engines use a chess-like FEN with piece letters such as `K A B N R C P` (elephant as `B`, horse as `N`); we use Fairy-Stockfish's dialect: upper case for Red, `w` when Red is to move, then the plies since the last capture and the move number. |
| Move text | Four characters, files `a`–`i` and ranks `0`–`9` counted from Red's side, for example `h2e2`. As an integer a move is `from * 90 + to`, with squares numbered `rank * 9 + file`. |
| Packed position | A position in 13 to 29 bytes: occupancy bits, side to move, capture clock, 4 bits per piece. Specified in `data/README.md`. |
| Perft | Count of leaf nodes of the legal-move tree to a given depth. The standard correctness test for move generation. |
| Perpetual check / chase | Repeating a position by endless checking or chasing; restricted by the rules; ours are in D-020. |

Perft counts from the start position: depth 1 = 44, depth 2 = 1,920,
depth 3 = 79,666, checked against `pyffish` 0.0.91 on every test run
(`tests/test_rules.py`); depth 4 = 3,290,240, checked by the slow tests.
depth 5 = 133,312,995, checked once, on 2026-12-30 (A-012 in
[ASSUMPTIONS.md](ASSUMPTIONS.md)).

## Measurement

| Term | Meaning |
| --- | --- |
| Elo | Rating scale where a difference `d` predicts an expected score `1 / (1 + 10^(-d/400))`. |
| Score fraction | `(wins + draws/2) / games`. |
| Pair | Two games from one opening with colours swapped; the unit of analysis. |
| Anchor | A fixed reference opponent present in every tournament, tying rating scales together. |
| SPRT | Sequential probability ratio test: a principled way to stop a match early. |
| A/A test | A player against an identical copy; must measure 0 Elo within its interval. |
| Confirmatory / exploratory | Pre-registered test of a hypothesis / open-ended look that cannot support a claim. |

## Compute

| Term | Meaning |
| --- | --- |
| FLOP | One floating-point operation (a count). One multiply-add = 2 FLOPs here. |
| GFLOP | 10^9 FLOPs. |
| FLOP/s | A rate; a property of hardware plus implementation. |
| MAC | Multiply-accumulate; `FLOPs = 2 × MACs`. |
| Budget tier | A named set of caps on the budget axes at which models are compared. |
| Budget card | A model's cost on every axis, as estimated beforehand and as measured. |
| Evaluation (network) | One forward pass of the model. A move may spend one or many. |
| Lot | One immutable body of training data made in one way for one purpose; the owner's "data batch". "Batch" alone means a minibatch. |
| Recipe | An immutable description of a training set: lots, shares, filters, order, sampling. What models share when they are "trained on the same data". |
| Model version | A folder `models/<name>/<MAJOR.MINOR.PATCH>/` holding the code that builds a network, its metadata and its README; frozen once weights of it are registered (D-037). |
| Model (registered) | One training of a model version: a checkpoint copied into the model store under an `MDL-nnn` ID, immutable files outside git, a manifest in git naming the version (D-024, D-037). A checkpoint in `runs/` is not yet one. |
| Foul | An illegal move or a move over its budget cap; the arena stops the match (D-025). |
| Augmentation | A symmetry of the board applied to a sample while it is read, never stored: `mirror-lr`, `color-swap`. A recipe gives each a share (D-028, D-029). |
| Lineage | The recipe and lot hashes recorded with a model, saying exactly which data it saw. |
| Factor | Anything that could explain a difference between two runs: code, model, training config, data recipe, seed, tier, evaluation assets. |
| Confound | A factor that differs between two runs without having been declared. |
| Yield (of a dataset) | The strength a fixed reference model reaches on it for a fixed training budget. |
| Compute unit (CU) | Colab's billing currency. Bought with money, burned per hour at a rate set by the runtime's GPU. Not a measure of computation. |
| Utilization | Achieved FLOP/s divided by the device's measured ceiling. Not the "GPU utilization" a system monitor shows. |
| GPU busy time | Share of time at least one kernel was running (NVML `utilization.gpu`). Detects an idle GPU, not an efficient one. |
| SM | Streaming multiprocessor: the unit of an NVIDIA GPU that executes kernels. SM activity and occupancy say how much of the chip a kernel fills. |
| Roofline | A performance model placing a workload under two ceilings, compute and memory bandwidth, to show which one binds. |
| Pre-flight gate | The short efficiency and cost check run before a job above 1 hour or 10 compute units. |
| Probe set | The frozen positions on which every checkpoint is scored the same way. |
| Reference hardware | The device on which wall-clock numbers are reported (D-002). |
