from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .profile import TasteProfile
from .store import ListingRecord, PersonalScore


@dataclass
class RankedFeedItem:
    rank: int
    listing: ListingRecord
    score: PersonalScore

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "listing_key": self.listing.listing_key,
            "source": self.listing.source,
            "title": self.listing.title,
            "brand": self.listing.brand,
            "price": self.listing.price,
            "currency": self.listing.currency,
            "price_display": self.listing.price_display,
            "size": self.listing.size,
            "condition": self.listing.condition,
            "url": self.listing.url,
            "image_url": self.listing.image_url,
            "image_cache_path": self.listing.image_cache_path,
            "source_query": self.listing.source_query,
            "taste_prob": self.score.taste_prob,
            "sub_scores": self.score.sub_scores,
            "model_id": self.score.model_id,
            "resolved_model": self.score.resolved_model,
            "cost_usd": self.score.cost_usd,
            "latency_s": self.score.latency_s,
            "image_status": self.score.image_status,
        }


def _dedupe_signature(rec: ListingRecord) -> tuple[str, str, str, str]:
    title_norm = " ".join((rec.title or "").lower().split())
    brand_norm = (rec.brand or "").lower().strip()
    price_norm = f"{rec.price:.2f}" if rec.price is not None else rec.price_display
    return (rec.source, brand_norm, title_norm, price_norm)


def _composite_sort_key(score: PersonalScore) -> tuple[float, float, float]:
    taste = score.taste_prob if score.taste_prob is not None else -1.0
    vibe = float(score.sub_scores.get("silhouette_vibe", taste))
    val = float(score.sub_scores.get("price_value", taste))
    return (round(taste, 6), round(vibe, 4), round(val, 4))


def select_morning_feed(
    listings: list[ListingRecord],
    scores_map: dict[str, PersonalScore],
    *,
    top_n: int = 10,
    seen_keys: set[str] | None = None,
    voted_keys: set[str] | None = None,
    voted_urls: set[str] | None = None,
    include_seen: bool = False,
    max_per_brand: int = 2,
    max_per_source: int | None = None,
    max_per_query: int = 4,
) -> list[RankedFeedItem]:
    seen = seen_keys or set()
    v_keys = voted_keys or set()
    v_urls = {u.strip().rstrip("/") for u in (voted_urls or set())}

    eligible: list[tuple[ListingRecord, PersonalScore]] = []
    for rec in listings:
        sc = scores_map.get(rec.listing_key)
        if sc is None or sc.taste_prob is None or sc.error:
            continue
        if rec.listing_key in v_keys or rec.url.strip().rstrip("/") in v_urls:
            continue
        if not include_seen and rec.listing_key in seen:
            continue
        eligible.append((rec, sc))

    eligible.sort(key=lambda pair: _composite_sort_key(pair[1]), reverse=True)

    candidates: list[tuple[ListingRecord, PersonalScore]] = []
    seen_urls: set[str] = set()
    seen_sigs: set[tuple[str, str, str, str]] = set()
    for rec, sc in eligible:
        norm_url = rec.url.strip().rstrip("/")
        sig = _dedupe_signature(rec)
        if norm_url in seen_urls or sig in seen_sigs:
            continue
        seen_urls.add(norm_url)
        seen_sigs.add(sig)
        candidates.append((rec, sc))

    distinct_sources = {rec.source for rec, _ in candidates}
    if max_per_source is None:
        source_cap = max(1, math.ceil(top_n * 0.6)) if len(distinct_sources) >= 2 else top_n
    else:
        source_cap = max_per_source

    chosen: list[tuple[ListingRecord, PersonalScore]] = []
    chosen_keys: set[str] = set()
    brand_ctr: Counter[str] = Counter()
    source_ctr: Counter[str] = Counter()
    query_ctr: Counter[str] = Counter()

    for rec, sc in candidates:
        if len(chosen) >= top_n:
            break
        brand_key = (rec.brand or "").strip().lower()
        query_key = (rec.source_query or "").strip().lower()
        if brand_key and brand_ctr[brand_key] >= max_per_brand:
            continue
        if source_ctr[rec.source] >= source_cap:
            continue
        if query_key and query_ctr[query_key] >= max_per_query:
            continue
        chosen.append((rec, sc))
        chosen_keys.add(rec.listing_key)
        if brand_key:
            brand_ctr[brand_key] += 1
        source_ctr[rec.source] += 1
        if query_key:
            query_ctr[query_key] += 1

    if len(chosen) < top_n:
        for rec, sc in candidates:
            if len(chosen) >= top_n:
                break
            if rec.listing_key in chosen_keys:
                continue
            chosen.append((rec, sc))
            chosen_keys.add(rec.listing_key)

    return [
        RankedFeedItem(rank=idx + 1, listing=rec, score=sc)
        for idx, (rec, sc) in enumerate(chosen)
    ]


def render_feed_markdown(
    items: list[RankedFeedItem],
    *,
    run_id: str,
    profile: TasteProfile,
    ingest_stats: list[dict[str, Any]],
    scoring_stats: dict[str, Any],
) -> str:
    lines: list[str] = [
        f"# Personal Clothing Morning Feed ({run_id})",
        "",
        f"- **Profile hash:** `{profile.profile_hash}` ({profile.summary_counts.get('liked', 0)} likes / {profile.summary_counts.get('disliked', 0)} dislikes)",
        f"- **Model:** `{scoring_stats.get('model_id')}` (resolved: {', '.join(scoring_stats.get('resolved_models') or []) or 'cached'})",
        f"- **Scored this run:** {scoring_stats.get('newly_scored', 0)} new + {scoring_stats.get('already_scored', 0)} cached | **Cost:** ${scoring_stats.get('total_cost_usd', 0.0):.6f} | **Mean latency:** {scoring_stats.get('mean_latency_s', 0.0):.3f}s",
        "",
        "| # | Match | Vibe / Value | Source | Brand | Price | Size | Listing |",
        "| ---: | ---: | :---: | --- | --- | ---: | --- | --- |",
    ]
    for item in items:
        rec = item.listing
        sc = item.score
        pct = f"{(sc.taste_prob or 0.0) * 100:.1f}%"
        vibe = sc.sub_scores.get("silhouette_vibe")
        val = sc.sub_scores.get("price_value")
        sub_str = f"{vibe * 100:.0f}% / {val * 100:.0f}%" if (vibe is not None and val is not None) else "-"
        title_clean = rec.title.replace("|", "/").strip() or "(untitled)"
        brand_clean = (rec.brand or "-").replace("|", "/")
        price_str = rec.price_display or (f"${rec.price:.2f}" if rec.price is not None else "-")
        size_str = rec.size or "-"
        lines.append(
            f"| {item.rank} | **{pct}** | {sub_str} | {rec.source} | {brand_clean} | {price_str} | {size_str} | [{title_clean}]({rec.url}) |"
        )

    lines.extend(["", "## Quick Vote Commands", ""])
    for item in items:
        lines.append(
            f"- `{item.listing.listing_key}` ({item.listing.title[:60]}): "
            f"`python personal_feed.py vote {item.listing.listing_key} up` / `down`"
        )
    lines.append("")
    return "\n".join(lines)


def write_feed_outputs(
    items: list[RankedFeedItem],
    *,
    output_prefix: str | Path,
    run_id: str,
    profile: TasteProfile,
    ingest_stats: list[dict[str, Any]],
    scoring_stats: dict[str, Any],
    image_stats: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json")
    md_path = prefix.with_suffix(".md")

    payload = {
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "profile_hash": profile.profile_hash,
        "standing_queries": profile.standing_queries,
        "ingest_stats": ingest_stats,
        "image_stats": image_stats,
        "scoring_stats": scoring_stats,
        "items": [item.to_dict() for item in items],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(
        render_feed_markdown(
            items,
            run_id=run_id,
            profile=profile,
            ingest_stats=ingest_stats,
            scoring_stats=scoring_stats,
        ),
        encoding="utf-8",
    )
    return json_path, md_path
