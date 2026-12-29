# data/ (module)

Reads and writes lots, the bodies of training data described in
[data/README.md](../../../data/README.md). Decision: D-023.

## Layout

| File | Contents |
| --- | --- |
| `lots.py` | `GamesWriter`, `GamesLot`, `PositionsWriter`, `PositionsLot` |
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

Recipe manifests, hash-verified loading and per-model input encoding
arrive with the first real lot; `scripts/generate_engine_games.py` already
writes a lot's manifest. So does the NNUE feature decoder,
once that family's feature set is designed.
