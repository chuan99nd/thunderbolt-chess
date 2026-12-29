"""Serve the dashboard: model design, experiments and runs, read from this checkout.

    uv run python scripts/dashboard.py [--port 8765] [--runs runs]

Read-only. It listens on this machine alone unless --host says otherwise.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from thunderbolt import dashboard


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 lets the network in")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--runs", type=Path, default=dashboard.REPO / "runs")
    args = parser.parse_args()
    server = dashboard.serve(args.host, args.port, runs_dir=args.runs)
    print(f"http://{args.host}:{server.server_port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
