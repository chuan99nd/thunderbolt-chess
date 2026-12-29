# data/ (module)

Reads and writes lots, the bodies of training data described in
[data/README.md](../../../data/README.md). Decision: D-023.

## Layout

| File | Contents |
| --- | --- |
| `lots.py` | `GamesWriter`, `GamesLot`, `PositionsWriter`, `PositionsLot` |
| `augment.py` | the board's symmetries, applied to decoded batches while reading (D-029) |
| `recipes.py` | registers a recipe; `Recipe` checks its hashes and yields training and validation batches |
| `generate.py` | games an external engine plays against itself, from balanced random openings, with its score or its candidate lines per ply; file hashes for the manifest |

## Rules

- **Writers check, readers trust.** A writer replays every game under the
  rules engine and refuses what it does not allow. A reader decodes without
  checking legality, which is what makes it fast; it still refuses a file
  whose size does not match `format.json`.
- **A lot directory is created once.** A writer refuses a directory that
  exists, and writes `format.json` last.
- **Decoding stays in the C core.** `boards` hands whole arrays to
  `rules.core` and gets boards back; no per-position Python loop belongs on
  a training path. `position` replays one position under the full rules and
  is the slow path the fast one is tested against.
- **The file formats are a contract.** A change to the meaning of a byte is
  a new schema name, not an edit: registered lots are immutable.

## Not built yet

Per-model input encoding, and the NNUE feature decoder once that family's
feature set is designed. Recipes read `games-v1` lots only, with no
filters or stages. A batch is assembled in numpy after the C decode;
augmenting half of it with both methods cost a third of the reading speed
(D-029, exploratory).
