"""python -m predictor update | evaluate"""
import argparse
import json
import logging
import sys
from pathlib import Path

from .pipeline import evaluate, update
from .sources import ALL_SEASONS, FootballData, OpenFootball, SourceError


def main() -> int:
    ap = argparse.ArgumentParser(prog="predictor")
    ap.add_argument("command", choices=["update", "evaluate"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--openfootball", metavar="FOLDER", help="test offline with a clone of openfootball/football.json")
    ap.add_argument("--allow-stale", action="store_true", help="accept old results (testing only)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    source = OpenFootball(a.openfootball) if a.openfootball else \
        FootballData(Path(a.cache_dir), seasons=ALL_SEASONS if a.command == "evaluate" else 6)
    try:
        if a.command == "update":
            update(source, a.data_dir, allow_stale=a.allow_stale)
        else:
            rep = evaluate(source, a.data_dir)
            print(json.dumps({k: rep[k] for k in ("matches", "model_1x2", "average_rates_1x2", "market", "clean_test",
                                               "best_price", "tiers", "weights", "gate") if k in rep},
                             indent=1, ensure_ascii=False))
    except SourceError as exc:
        # ::error:: makes the message visible on the GitHub Actions run page.
        print(f"::error::No update made, existing data kept. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
