#!/usr/bin/env python3
"""Personal Clothing Finder CLI.

Subcommands:
  build-profile   Extract Ryan's TasteProfile + standing queries from user_profile.db
  run             Ingest Vinted + Depop arrivals, score with Jev 1.16 + photos, emit morning feed
  vote            Record +1/-1 feedback on a listing_key so the next build-profile learns from it
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from personal_finder.feed import select_morning_feed, write_feed_outputs
from personal_finder.image_cache import default_image_cache_dir
from personal_finder.ingest import (
    DEFAULT_VINTED_REPO,
    cache_listing_images,
    ingest_depop,
    ingest_vinted,
)
from personal_finder.profile import (
    TasteProfile,
    build_taste_profile,
    get_voted_urls_from_user_db,
    load_taste_profile,
)
from personal_finder.ranker import (
    DEFAULT_MODEL_ID,
    load_dotenv_key,
    score_unscored_listings,
)
from personal_finder.store import PersonalFinderStore

REPO_ROOT = Path(__file__).resolve().parent


def _print_profile_summary(profile: TasteProfile, saved_path: Path) -> None:
    c = profile.summary_counts
    liked_p = profile.price_bands.get("liked") or {}
    print(f"Saved taste profile -> {saved_path} (hash={profile.profile_hash})")
    print(
        f"Votes: {c.get('total_labeled', 0)} total "
        f"({c.get('liked', 0)} liked, {c.get('disliked', 0)} disliked; "
        f"piece_votes={c.get('piece_votes', 0)}, saved={c.get('saved_items', 0)}, "
        f"personal_votes={c.get('personal_votes', 0)})"
    )
    print(f"Styles: {', '.join(profile.styles)} | Gender: {profile.gender}")
    print(
        f"Liked price band: median ${liked_p.get('median')} "
        f"(IQR ${liked_p.get('p25')}-${liked_p.get('p75')}, "
        f"range ${liked_p.get('min')}-${liked_p.get('max')})"
    )
    top_liked = ", ".join(f"{b['brand']} ({b['likes']}W/{b['dislikes']}L)" for b in profile.liked_brands[:6])
    top_disliked = ", ".join(f"{b['brand']} ({b['likes']}W/{b['dislikes']}L)" for b in profile.disliked_brands[:6])
    print(f"Top liked brands:    {top_liked or '(none)'}")
    print(f"Top disliked brands: {top_disliked or '(none)'}")
    print("Standing queries:")
    for idx, q in enumerate(profile.standing_queries, 1):
        print(f"  {idx}. {q}")


def cmd_build_profile(args: argparse.Namespace) -> int:
    profile = build_taste_profile(
        user_db_path=Path(args.user_db),
        search_db_path=Path(args.search_db),
        personal_db_path=Path(args.db),
    )
    saved = profile.save(Path(args.profile))
    _print_profile_summary(profile, saved)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    profile_path = Path(args.profile)
    if args.rebuild_profile or not profile_path.exists():
        profile = build_taste_profile(
            user_db_path=Path(args.user_db),
            search_db_path=Path(args.search_db),
            personal_db_path=Path(args.db),
        )
        profile.save(profile_path)
    else:
        profile = load_taste_profile(profile_path)

    sources = [s.strip().lower() for s in args.sources.split(",") if s.strip()]
    queries = profile.standing_queries[: max(1, args.max_queries)]
    api_key = load_dotenv_key("OPENROUTER_API_KEY", repo_root=REPO_ROOT)
    if not api_key:
        print("Error: OPENROUTER_API_KEY not found in environment or .env", file=sys.stderr)
        return 2

    cache_dir = Path(args.image_cache) if args.image_cache else default_image_cache_dir(REPO_ROOT)
    user_voted_urls = get_voted_urls_from_user_db(Path(args.user_db))

    with PersonalFinderStore(Path(args.db)) as store:
        personal_voted_keys, personal_voted_urls = store.get_voted_keys_and_urls()
        all_voted_urls = user_voted_urls | personal_voted_urls

        ingest_stats: list[dict] = []
        active_keys: list[str] = []

        if "vinted" in sources:
            v_stats = ingest_vinted(
                store,
                queries,
                limit_per_query=args.limit_per_query,
                domain=args.vinted_domain,
                vinted_repo=Path(args.vinted_repo),
            )
            ingest_stats.append(v_stats)
            active_keys.extend(v_stats["listing_keys"])

        if "depop" in sources:
            d_stats = ingest_depop(
                store,
                queries,
                search_db_path=Path(args.search_db),
                limit_per_query=args.limit_per_query,
                live_depop=args.live_depop,
                depop_repo=REPO_ROOT,
                exclude_urls=all_voted_urls,
            )
            ingest_stats.append(d_stats)
            active_keys.extend(d_stats["listing_keys"])

        if active_keys:
            candidates = store.get_listings(keys=active_keys)
        else:
            candidates = store.get_listings(sources=sources)

        image_stats = None
        if args.with_images and candidates:
            image_stats = cache_listing_images(store, candidates, cache_dir=cache_dir)

        scores_map, scoring_stats = score_unscored_listings(
            store,
            candidates,
            profile,
            api_key=api_key,
            model_id=args.model,
            with_images=args.with_images,
            cache_dir=cache_dir,
            max_workers=args.workers,
        )

        seen_keys = store.get_seen_listing_keys()
        ranked = select_morning_feed(
            candidates,
            scores_map,
            top_n=args.top,
            seen_keys=seen_keys,
            voted_keys=personal_voted_keys,
            voted_urls=all_voted_urls,
            include_seen=args.include_seen,
        )

        run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
        if ranked and not args.dry_run_history:
            store.record_feed_run(
                run_id,
                [(item.listing.listing_key, float(item.score.taste_prob or 0.0)) for item in ranked],
            )

    json_path, md_path = write_feed_outputs(
        ranked,
        output_prefix=Path(args.output),
        run_id=run_id,
        profile=profile,
        ingest_stats=ingest_stats,
        scoring_stats=scoring_stats,
        image_stats=image_stats,
    )

    print(f"=== Personal Morning Feed ({run_id}) ===")
    for st in ingest_stats:
        print(
            f"  [{st['source']}] fetched={st['fetched']} (new={st['inserted']}, updated={st['updated']})"
            + (f" errors={len(st['errors'])}" if st["errors"] else "")
        )
    if image_stats:
        print(
            f"  [images] loaded={image_stats['loaded']}/{image_stats['total']} "
            f"(cached={image_stats['cached']}, downloaded={image_stats['downloaded']}, failed={image_stats['failed']}) "
            f"dir={image_stats['cache_dir']}"
        )
    print(
        f"  [jev] model={scoring_stats['model_id']} resolved={scoring_stats['resolved_models']} "
        f"scored={scoring_stats['newly_scored']} (+{scoring_stats['already_scored']} cached) "
        f"cost=${scoring_stats['total_cost_usd']:.6f} mean_latency={scoring_stats['mean_latency_s']:.3f}s"
    )
    print("")
    for item in ranked:
        rec = item.listing
        sc = item.score
        pct = (sc.taste_prob or 0.0) * 100.0
        print(
            f"{item.rank:2d}. [{pct:5.1f}%] ({rec.source}) {rec.price_display or '-'} | "
            f"{rec.brand or 'Unbranded'} | {rec.title}"
        )
        print(f"    key={rec.listing_key}  {rec.url}")
    print(f"\nSaved feed -> {json_path} and {md_path}")
    return 0


def cmd_vote(args: argparse.Namespace) -> int:
    label = 1 if args.direction == "up" else -1
    with PersonalFinderStore(Path(args.db)) as store:
        res = store.record_vote(args.listing_key, label, note=args.note or "")
    verb = "THUMBS UP (+1)" if label == 1 else "THUMBS DOWN (-1)"
    print(f"Recorded {verb} for {res['listing_key']} ({res['title'] or 'not yet in store'})")
    print("Run 'python personal_feed.py build-profile' to refresh your taste profile.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Ryan's Personal Clothing Finder (Vinted + Depop + Jev 1.16)")
    p.add_argument("--db", default=str(REPO_ROOT / "personal_finder.sqlite"), help="SQLite store path")
    p.add_argument("--user-db", default=str(REPO_ROOT / "user_profile.db"), help="Existing user_profile.db path")
    p.add_argument("--search-db", default=str(REPO_ROOT / ".cache" / "search.sqlite"), help="Depop search cache SQLite path")
    p.add_argument("--profile", default=str(REPO_ROOT / "personal_taste_profile.json"), help="TasteProfile JSON path")

    sub = p.add_subparsers(dest="command", required=True)

    sp_prof = sub.add_parser("build-profile", help="Extract TasteProfile and standing queries from vote history")
    sp_prof.set_defaults(func=cmd_build_profile)

    sp_run = sub.add_parser("run", help="Ingest arrivals, score with Jev 1.16, and emit morning feed")
    sp_run.add_argument("--sources", default="vinted,depop", help="Comma-separated sources: vinted,depop")
    sp_run.add_argument("--max-queries", type=int, default=3, help="Max standing queries to run")
    sp_run.add_argument("--limit-per-query", type=int, default=12, help="Listings per query per source")
    sp_run.add_argument("--top", type=int, default=10, help="Number of items in the morning feed")
    sp_run.add_argument("--with-images", dest="with_images", action="store_true", default=True, help="Score with listing photos (default)")
    sp_run.add_argument("--no-images", dest="with_images", action="store_false", help="Score text-only without photos")
    sp_run.add_argument("--include-seen", action="store_true", help="Allow items already shown in feed_history")
    sp_run.add_argument("--live-depop", action="store_true", help="Also run live depop-finder search.py")
    sp_run.add_argument("--rebuild-profile", action="store_true", help="Rebuild taste profile before running")
    sp_run.add_argument("--dry-run-history", action="store_true", help="Do not record shown items in feed_history")
    sp_run.add_argument("--model", default=DEFAULT_MODEL_ID, help="OpenRouter Decisions model ID")
    sp_run.add_argument("--workers", type=int, default=4, help="Concurrent Jev scoring workers")
    sp_run.add_argument("--vinted-repo", default=str(DEFAULT_VINTED_REPO), help="Path to vinted-finder repo")
    sp_run.add_argument("--vinted-domain", default="vinted.com", help="Vinted domain (default vinted.com)")
    sp_run.add_argument("--image-cache", default=None, help="Override image cache directory")
    sp_run.add_argument("--output", default=str(REPO_ROOT / "morning_feed"), help="Output prefix for .json and .md")
    sp_run.set_defaults(func=cmd_run)

    sp_vote = sub.add_parser("vote", help="Record +1/-1 feedback for a listing_key")
    sp_vote.add_argument("listing_key", help="Listing key (e.g. vinted:12345 or depop:slug)")
    sp_vote.add_argument("direction", choices=("up", "down"), help="Thumbs up or down")
    sp_vote.add_argument("--note", default="", help="Optional short reason")
    sp_vote.set_defaults(func=cmd_vote)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
