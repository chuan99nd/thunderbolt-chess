"""List the registered models and check the files of each against its manifest.

uv run python scripts/list_models.py
"""

from __future__ import annotations

from thunderbolt import model_store


def main() -> None:
    print(f"store: {model_store.store_dir()}")
    for manifest in model_store.manifests():
        try:
            model_store.load(manifest["id"])
            state = "ok"
        except model_store.StoreError as error:
            state = f"UNUSABLE: {error}"
        run = manifest["run"]
        print(
            f"{manifest['id']}  model={manifest['model']}  data={run['factors']['data_recipe']}  "
            f"seeds={run['factors']['seeds']}  step={manifest['step']}  "
            f"commit={run['git']['commit'][:7]}  experiment={run['experiment']}  "
            f"exploratory={run['exploratory']}  {state}"
        )


if __name__ == "__main__":
    main()
