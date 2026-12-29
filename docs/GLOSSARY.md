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
| FEN | Text encoding of a position. Xiangqi engines use a chess-like FEN with piece letters such as `K A B N R C P` (elephant as `B`, horse as `N`); the exact dialect is fixed when the rules engine is written. |
| Perft | Count of leaf nodes of the legal-move tree to a given depth. The standard correctness test for move generation. |
| Perpetual check / chase | Repeating a position by endless checking or chasing; restricted by the rules, details vary by ruleset (Q-004). |

Reference perft counts from the start position, recalled from memory and
therefore `UNVERIFIED` — confirm against an independent engine before using
them as a test oracle (INV-5): depth 1 = 44, depth 2 = 1,920,
depth 3 = 79,666, depth 4 = 3,290,240.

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
| Budget tier | A named, fixed compute allowance at which models are compared. |
| Utilization | Achieved FLOP/s divided by the device's peak FLOP/s. |
| Reference hardware | The device on which wall-clock numbers are reported (D-002). |
