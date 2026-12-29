#!/usr/bin/env python3
"""Launch the localhost Lemon swipe deck for Vinted & Depop listings."""

from __future__ import annotations

import argparse
from pathlib import Path

from swipe_deck import SwipeDeckStore, create_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Lemon localhost swipe deck.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parent),
        help="Path to depop-finder repo root",
    )
    args = parser.parse_args()

    store = SwipeDeckStore(args.repo_root)
    stats = store.get_stats()
    server = create_server(args.repo_root, host=args.host, port=args.port, store=store)
    print(
        f"Lemon running at http://{args.host}:{args.port} "
        f"({stats['total_cards']} cards: {stats['vinted_count']} Vinted, "
        f"{stats['depop_count']} Depop, {stats['scored_count']} Jev-scored, "
        f"{stats['local_image_count']} cached photos)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
