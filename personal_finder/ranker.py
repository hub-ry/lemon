from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from .image_cache import default_image_cache_dir, get_cached_image
from .profile import TasteProfile
from .store import ListingRecord, PersonalFinderStore, PersonalScore, utc_now_iso

OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/v1/decisions"
DEFAULT_MODEL_ID = "typesafe/jev-1.16"
JEV_116_INPUT_PER_1M_USD = 0.021

TASTE_QUESTIONS: dict[str, dict[str, str]] = {
    "taste_match": {
        "type": "noul",
        "instructions": (
            "Given Ryan's personal taste profile (styles, liked/disliked brands, "
            "preferred sizes, price band, positive/negative keywords, and liked vs "
            "disliked examples) and this listing's text + photo, would Ryan give "
            "this piece a thumbs-up for his personal wardrobe? Answer yes only if "
            "it genuinely fits his taste, not just generic clothing."
        ),
    },
    "silhouette_vibe": {
        "type": "noul",
        "instructions": (
            "Does this item's silhouette, fit, color palette, and visual vibe "
            "match Ryan's Dark Academia / vintage Streetwear aesthetic (clean "
            "layerable pieces, relaxed or classic proportions — avoiding skinny "
            "fits, overly loud/clashing patterns, or dated formalwear he downvotes)?"
        ),
    },
    "price_value": {
        "type": "noul",
        "instructions": (
            "Is the listed price a strong value within Ryan's preferred price band "
            "for this specific brand, garment type, and visible condition?"
        ),
    },
}


def load_dotenv_key(env_var: str = "OPENROUTER_API_KEY", repo_root: Path | None = None) -> str | None:
    val = os.environ.get(env_var)
    if val:
        return val.strip()
    root = repo_root or Path(__file__).resolve().parent.parent
    env_path = root / ".env"
    if not env_path.exists():
        return None
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == env_var:
            cleaned = v.strip().strip('"').strip("'")
            if cleaned:
                return cleaned
    return None


def build_jev_decisions_payload(
    listing: ListingRecord,
    profile: TasteProfile,
    *,
    model_id: str = DEFAULT_MODEL_ID,
    image_data_url: str | None = None,
) -> dict[str, Any]:
    listing_state: dict[str, Any] = {
        "source": listing.source,
        "title": listing.title,
        "brand": listing.brand or "Unknown",
        "price": listing.price_display or (f"${listing.price:.2f}" if listing.price is not None else "Unknown"),
        "currency": listing.currency,
        "size": listing.size or "Unknown",
        "condition": listing.condition or "Unknown",
        "category": listing.category or "Unknown",
        "color": listing.color or "Unknown",
        "search_query": listing.source_query,
    }
    state_obj: dict[str, Any] = {
        "candidate_listing": listing_state,
        "user_taste_profile": profile.to_prompt_context(),
    }

    state: Any = state_obj
    if image_data_url:
        state = [
            state_obj,
            {"type": "image_url", "image_url": {"url": image_data_url}},
        ]

    return {
        "model": model_id,
        "state": state,
        "questions": TASTE_QUESTIONS,
    }


def parse_jev_decisions_response(
    body: dict[str, Any],
    *,
    listing_key: str,
    model_id: str,
    profile_hash: str,
    latency_s: float,
    image_status: str,
) -> PersonalScore:
    answers = body.get("answers") or {}
    sub_scores: dict[str, float] = {}
    for q_name in ("taste_match", "silhouette_vibe", "price_value"):
        q_ans = answers.get(q_name) or {}
        val = q_ans.get("noul")
        if val is not None:
            sub_scores[q_name] = round(float(val), 6)

    taste_prob = sub_scores.get("taste_match")
    usage = body.get("usage") or {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    reported_cost = usage.get("cost")
    if isinstance(reported_cost, (int, float)):
        cost_usd = float(reported_cost)
    else:
        cost_usd = (in_tok / 1_000_000.0) * JEV_116_INPUT_PER_1M_USD

    resolved_model = body.get("model")
    error = None if taste_prob is not None else "Missing answers.taste_match.noul in response"

    return PersonalScore(
        listing_key=listing_key,
        model_id=model_id,
        resolved_model=str(resolved_model) if resolved_model else None,
        profile_hash=profile_hash,
        taste_prob=taste_prob,
        sub_scores=sub_scores,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cost_usd=cost_usd,
        latency_s=round(latency_s, 4),
        image_status=image_status,
        error=error,
        scored_at=utc_now_iso(),
    )


def score_listing(
    listing: ListingRecord,
    profile: TasteProfile,
    *,
    api_key: str,
    model_id: str = DEFAULT_MODEL_ID,
    with_images: bool = True,
    cache_dir: Path | None = None,
    decisions_url: str = OPENROUTER_DECISIONS_URL,
    timeout: float = 30.0,
    urlopen_fn: Callable[..., Any] = urllib.request.urlopen,
) -> PersonalScore:
    image_data_url: str | None = None
    image_status = "not_requested"
    if with_images:
        image_data_url, _, img_stat = get_cached_image(listing.image_url, cache_dir=cache_dir)
        image_status = f"used ({img_stat})" if image_data_url else f"fallback_text ({img_stat})"

    payload = build_jev_decisions_payload(
        listing,
        profile,
        model_id=model_id,
        image_data_url=image_data_url,
    )
    req = urllib.request.Request(
        decisions_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    t0 = time.perf_counter()
    try:
        with urlopen_fn(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        latency_s = time.perf_counter() - t0
        return parse_jev_decisions_response(
            body,
            listing_key=listing.listing_key,
            model_id=model_id,
            profile_hash=profile.profile_hash,
            latency_s=latency_s,
            image_status=image_status,
        )
    except urllib.error.HTTPError as exc:
        latency_s = time.perf_counter() - t0
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:200]
        except Exception:
            err_body = ""
        finally:
            try:
                exc.close()
            except Exception:
                pass
        return PersonalScore(
            listing_key=listing.listing_key,
            model_id=model_id,
            profile_hash=profile.profile_hash,
            taste_prob=None,
            latency_s=round(latency_s, 4),
            image_status=image_status,
            error=f"HTTP {exc.code}: {err_body}",
            scored_at=utc_now_iso(),
        )
    except Exception as exc:
        latency_s = time.perf_counter() - t0
        return PersonalScore(
            listing_key=listing.listing_key,
            model_id=model_id,
            profile_hash=profile.profile_hash,
            taste_prob=None,
            latency_s=round(latency_s, 4),
            image_status=image_status,
            error=f"{type(exc).__name__}: {exc}",
            scored_at=utc_now_iso(),
        )


def score_unscored_listings(
    store: PersonalFinderStore,
    listings: list[ListingRecord],
    profile: TasteProfile,
    *,
    api_key: str,
    model_id: str = DEFAULT_MODEL_ID,
    with_images: bool = True,
    cache_dir: Path | None = None,
    max_workers: int = 4,
    timeout: float = 30.0,
    urlopen_fn: Callable[..., Any] = urllib.request.urlopen,
) -> tuple[dict[str, PersonalScore], dict[str, Any]]:
    resolved_cache = cache_dir or default_image_cache_dir()
    keys = [rec.listing_key for rec in listings]
    existing = store.get_scores_map(
        model_id=model_id,
        profile_hash=profile.profile_hash,
        listing_keys=keys,
    )
    to_score: list[ListingRecord] = []
    seen_to_score: set[str] = set()
    for rec in listings:
        if rec.listing_key not in existing and rec.listing_key not in seen_to_score:
            seen_to_score.add(rec.listing_key)
            to_score.append(rec)

    run_stats: dict[str, Any] = {
        "model_id": model_id,
        "resolved_models": set(),
        "already_scored": len(existing),
        "newly_scored": 0,
        "failed": 0,
        "total_cost_usd": 0.0,
        "total_input_tokens": 0,
        "latencies_s": [],
        "errors": [],
    }

    if to_score:
        workers = max(1, min(max_workers, len(to_score)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(
                    score_listing,
                    rec,
                    profile,
                    api_key=api_key,
                    model_id=model_id,
                    with_images=with_images,
                    cache_dir=resolved_cache,
                    timeout=timeout,
                    urlopen_fn=urlopen_fn,
                ): rec
                for rec in to_score
            }
            for fut in as_completed(futs):
                sc = fut.result()
                store.save_score(sc)
                run_stats["latencies_s"].append(sc.latency_s)
                if sc.error or sc.taste_prob is None:
                    run_stats["failed"] += 1
                    run_stats["errors"].append(f"{sc.listing_key}: {sc.error}")
                else:
                    run_stats["newly_scored"] += 1
                    run_stats["total_cost_usd"] += sc.cost_usd
                    run_stats["total_input_tokens"] += sc.input_tokens
                    if sc.resolved_model:
                        run_stats["resolved_models"].add(sc.resolved_model)
                    existing[sc.listing_key] = sc

    lats = sorted(run_stats["latencies_s"])
    run_stats["resolved_models"] = sorted(run_stats["resolved_models"])
    run_stats["mean_latency_s"] = round(sum(lats) / len(lats), 3) if lats else 0.0
    run_stats["p50_latency_s"] = round(lats[len(lats) // 2], 3) if lats else 0.0
    run_stats["total_cost_usd"] = round(run_stats["total_cost_usd"], 6)
    del run_stats["latencies_s"]

    return existing, run_stats
