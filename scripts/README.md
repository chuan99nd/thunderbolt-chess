# scripts/

Thin command-line entry points: parse arguments, load a config, call into
`src/thunderbolt/`, write results with provenance. No logic that deserves a
test lives here; if it does, move it into the package.

## Rules

- One script per verb (for example generate data, train, play a match, fit
  ratings, benchmark). Add a script when the first experiment needs it.
- A script takes a config path and an output directory; it does not hardcode
  either. The model-store scripts are the exception: the store's place is
  fixed by `models/README.md`.
- A script refuses to write results from a dirty git tree unless told
  explicitly that the run is exploratory (INV-6).
- Every script runs at toy scale on the laptop in under a minute, so it can
  be smoke-tested before paid compute (INV-9).
