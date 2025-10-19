from __future__ import annotations

import argparse

from promise_games.config import load_config
from promise_games.engine.metrics import build_round_metrics, plot_metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()

    cfg = load_config()
    df, events_path = build_round_metrics(args.run_id, cfg.runs_root)
    if df.empty:
        print("No events found.")
        return
    print(df.head())
    if args.plot:
        plot_metrics(args.run_id, cfg.runs_root)
        print("Plots written.")


if __name__ == "__main__":
    main()

