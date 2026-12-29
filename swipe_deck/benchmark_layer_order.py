from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import mimetypes
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from swipe_deck.data import SwipeDeckStore
from personal_finder.ranker import load_dotenv_key

HERE = Path(__file__).resolve().parent
BEFORE_MODULE = HERE / "benchmark_layer_order_before" / "outfits.py"
RESULTS = HERE / "benchmark_layer_order_results.json"
TMP_DB = Path("/tmp/lem16/bench_outfits.sqlite")
SSD_CACHE = Path("/Volumes/EXTREME/depop-finder-image-cache")
SAMPLE_COUNT = 50
SEED = 0
JEV_SUBSET = 10
MODEL_ID = "typesafe/jev-1.16"
DECISIONS_URL = "https://openrouter.ai/api/v1/decisions"
SLOTS = ("outerwear", "top", "bottom", "accessory")

LETTER = {"xxs": 1, "xs": 1, "s": 2, "small": 2, "m": 3, "medium": 3, "med": 3, "l": 4, "large": 4,
          "xl": 5, "xxl": 6, "2xl": 6, "xxxl": 7, "3xl": 7, "4xl": 8, "xxxxl": 8}


def waist_rank(w: int) -> int:
    if w <= 28:
        return 1
    if w <= 31:
        return 2
    if w <= 34:
        return 3
    if w <= 37:
        return 4
    if w <= 40:
        return 5
    if w <= 43:
        return 6
    return 7


def frozen_size_rank(item: dict[str, Any], slot: str) -> int | None:
    s = (item.get("size") or "").strip().lower()
    if slot == "accessory":
        return None
    if s in LETTER:
        return LETTER[s]
    m = re.fullmatch(r"w?\s*(\d{2})\s*(?:\"|in|w)?", s) or re.search(r"\b(\d{2})\s*[x×]\s*\d{2}\b", s)
    if m:
        w = int(m.group(1))
        if w >= 24:
            return waist_rank(w)
    return None


def frozen_text(item: dict[str, Any]) -> str:
    return " ".join(str(item.get(k) or "") for k in ("title", "listing_key", "url", "garment_type")).lower().replace("-", " ")


HEAVY_WORDS = r"(thermal|sherpa|fleece|lined|lining|quilted|heavyweight|padded|insulated|pile)"


def frozen_tier(item: dict[str, Any], slot: str) -> str:
    t = frozen_text(item)
    title = (item.get("title") or "").lower()
    is_hoodie = bool(re.search(r"hoodie|hooded sweatshirt", t))
    if is_hoodie and (re.search(r"\bzip", t) or re.search(HEAVY_WORDS, t)):
        return "outer"
    if slot == "outerwear" or re.search(r"\b(jacket|coat|parka|bomber|windbreaker)\b", title):
        return "outer"
    if re.search(r"hoodie|sweatshirt|sweater|jumper|knit|pullover|pull ?over|cardigan|flannel|overshirt|cpo|crewneck|vest", t):
        return "mid"
    return "base"


WEIGHT = {"base": 1, "mid": 2, "outer": 3}


def frozen_eval(items: dict[str, dict[str, Any]]) -> dict[str, Any]:
    o, t, b = items.get("outerwear"), items.get("top"), items.get("bottom")
    layer_violation = False
    reasons: list[str] = []
    if o and t:
        tt, ot = frozen_tier(t, "top"), frozen_tier(o, "outerwear")
        if WEIGHT[tt] > WEIGHT[ot]:
            layer_violation = True
            reasons.append(f"top ({tt}) is heavier than outerwear ({ot})")
        elif tt == "outer":
            layer_violation = True
            reasons.append("outer-tier top (heavy zip / thermal-lined hoodie or jacket) stacked under outerwear")
    ro = frozen_size_rank(o, "outerwear") if o else None
    rt = frozen_size_rank(t, "top") if t else None
    rb = frozen_size_rank(b, "bottom") if b else None
    top_gt_outer = bool(rt is not None and ro is not None and rt > ro)
    gaps = [abs(r - rb) for r in (rt, ro) if r is not None and rb is not None]
    upper_lower_gap = max(gaps) if gaps else None
    gap_flag = upper_lower_gap is not None and upper_lower_gap > 2
    if top_gt_outer:
        reasons.append(f"top size rank {rt} > outerwear size rank {ro}")
    if gap_flag:
        reasons.append(f"upper/lower size gap {upper_lower_gap} > 2")
    size_mismatch = top_gt_outer or gap_flag
    return {
        "layer_order_violation": layer_violation,
        "top_larger_than_outerwear": top_gt_outer,
        "upper_lower_gap": upper_lower_gap,
        "upper_lower_gap_flag": gap_flag,
        "size_mismatch": size_mismatch,
        "valid_wearable": not layer_violation and not size_mismatch,
        "reasons": reasons,
        "tiers": {s: frozen_tier(items[s], s) for s in ("top", "outerwear") if s in items},
        "size_ranks": {k: v for k, v in (("outerwear", ro), ("top", rt), ("bottom", rb))},
    }


def load_module(phase: str):
    if phase == "before":
        spec = importlib.util.spec_from_file_location("outfits_before", BEFORE_MODULE)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader
        spec.loader.exec_module(mod)
        return mod
    from swipe_deck import outfits as mod
    return mod


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    def rate(k: str) -> float:
        return round(sum(1 for r in rows if r["eval"][k]) / n, 4) if n else 0.0
    return {
        "n_outfits": n,
        "layer_order_violations": sum(1 for r in rows if r["eval"]["layer_order_violation"]),
        "layer_order_violation_rate": rate("layer_order_violation"),
        "top_larger_than_outerwear": sum(1 for r in rows if r["eval"]["top_larger_than_outerwear"]),
        "upper_lower_gap_gt2": sum(1 for r in rows if r["eval"]["upper_lower_gap_flag"]),
        "size_mismatches": sum(1 for r in rows if r["eval"]["size_mismatch"]),
        "size_mismatch_rate": rate("size_mismatch"),
        "valid_wearable": sum(1 for r in rows if r["eval"]["valid_wearable"]),
        "valid_wearable_rate": rate("valid_wearable"),
        "mean_composer_score": round(sum(r["composer_score"] for r in rows) / n, 4) if n else None,
        "distinct_tops_used": len({r["items"].get("top", {}).get("listing_key") for r in rows} - {None}),
        "distinct_outerwear_used": len({r["items"].get("outerwear", {}).get("listing_key") for r in rows} - {None}),
        "distinct_bottoms_used": len({r["items"].get("bottom", {}).get("listing_key") for r in rows} - {None}),
    }


def jev_score(store: Any, items: dict[str, Any], api_key: str) -> dict[str, Any]:
    head: dict[str, Any] = {
        "task": "Judge whether this composed secondhand outfit can physically be worn as layered, and how cohesive it is.",
        "outfit": [
            {"slot": s, "title": items[s].get("title", ""), "brand": items[s].get("brand", ""), "size": items[s].get("size", "")}
            for s in SLOTS if s in items
        ],
        "photos_attached_in_order": [],
    }
    state: list[Any] = [head]
    used = 0
    ssd_hits = 0
    for s in SLOTS:
        if s not in items:
            continue
        key = items[s].get("listing_key")
        try:
            local_path, _ = store.get_image_target(key)
        except Exception:
            local_path = None
        if not local_path:
            continue
        p = Path(local_path)
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        if str(p).startswith(str(SSD_CACHE)):
            ssd_hits += 1
        mime = mimetypes.guess_type(str(p))[0] or "image/jpeg"
        try:
            from personal_finder.image_cache import resize_to_jpeg
            raw = resize_to_jpeg(raw, max_pixels=512 * 512)[0]
            mime = "image/jpeg"
        except Exception:
            pass
        state.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")}})
        head["photos_attached_in_order"].append(s)
        used += 1
    questions = {
        "layering_order": {
            "type": "noul",
            "instructions": (
                "Look at the photos and titles. Are the upper-body layers in a sensible wearing order, with lighter "
                "base or mid layers (tee, shirt, knit, light pullover) underneath a heavier outer layer (jacket, coat), "
                "and no bulky outer-type garment such as a heavy zip hoodie, thermal-lined hoodie, sherpa or fleece "
                "jacket stacked underneath another jacket?"
            ),
        },
        "physical_wearability": {
            "type": "noul",
            "instructions": (
                "Considering the listed sizes and the bulk visible in the photos, could one person physically wear all "
                "of these pieces together comfortably: the top fitting underneath the outerwear (not a larger top under "
                "a smaller jacket) and the bottoms proportionate to the upper pieces?"
            ),
        },
        "overall_fit_cohesion": {
            "type": "noul",
            "instructions": (
                "Overall, do these pieces work together as one cohesive, wearable outfit in silhouette, colour, "
                "texture and aesthetic?"
            ),
        },
    }
    payload = {"model": MODEL_ID, "state": state, "questions": questions}
    req = urllib.request.Request(
        DECISIONS_URL, data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}, method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return {"ok": False, "error": f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:200]}"}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    latency = time.perf_counter() - t0
    ans = body.get("answers") or {}
    subs = {q: round(float(ans[q]["noul"]), 4) for q in questions if isinstance(ans.get(q), dict) and ans[q].get("noul") is not None}
    usage = body.get("usage") or {}
    return {
        "ok": bool(subs),
        "model": body.get("model") or MODEL_ID,
        **subs,
        "mean": round(sum(subs.values()) / len(subs), 4) if subs else None,
        "images_used": used,
        "ssd_images": ssd_hits,
        "cost_usd": usage.get("cost"),
        "latency_s": round(latency, 3),
    }


def pick_subset(rows: list[dict[str, Any]], k: int) -> list[int]:
    n = len(rows)
    if n <= k:
        return list(range(n))
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("before", "after"), required=True)
    ap.add_argument("--jev", action="store_true")
    ap.add_argument("--jev-subset", type=int, default=JEV_SUBSET)
    args = ap.parse_args()

    mod = load_module(args.phase)
    store = SwipeDeckStore(REPO)
    TMP_DB.parent.mkdir(parents=True, exist_ok=True)
    composer = mod.OutfitComposer(store, db_path=TMP_DB)

    slots = composer.get_slots()
    t0 = time.perf_counter()
    gen = composer.generate(count=SAMPLE_COUNT, seed=SEED)
    gen_s = time.perf_counter() - t0

    rows = []
    for o in gen["outfits"]:
        ev = frozen_eval(o["items"])
        rows.append({
            "index": o["index"],
            "outfit_id": o["outfit_id"],
            "title": o["title"],
            "is_wildcard": o["is_wildcard"],
            "composer_score": o["metrics"]["score"],
            "layer_order_summary": o.get("layer_order_summary"),
            "items": {s: {k: it.get(k) for k in ("listing_key", "title", "brand", "size")} for s, it in o["items"].items()},
            "eval": ev,
        })

    pool = slots["slots"]
    combos = 0
    bad_layer = bad_size = valid = 0
    for o in pool["outerwear"]:
        for t in pool["top"]:
            for b in pool["bottom"]:
                ev = frozen_eval({"outerwear": o, "top": t, "bottom": b})
                combos += 1
                bad_layer += ev["layer_order_violation"]
                bad_size += ev["size_mismatch"]
                valid += ev["valid_wearable"]

    phase_result: dict[str, Any] = {
        "phase": args.phase,
        "module": str(BEFORE_MODULE if args.phase == "before" else HERE / "outfits.py"),
        "sample": {"count_requested": SAMPLE_COUNT, "seed": SEED, "count_returned": gen["count"], "generate_seconds": round(gen_s, 2)},
        "slot_counts": slots["counts"],
        "liked_total": slots["liked_total"],
        "metrics": summarize(rows),
        "pool_combos": {
            "n": combos,
            "layer_order_violation_rate": round(bad_layer / combos, 4) if combos else None,
            "size_mismatch_rate": round(bad_size / combos, 4) if combos else None,
            "valid_wearable_rate": round(valid / combos, 4) if combos else None,
        },
        "kapital_k_labels": sum(
            1 for r in rows for it in r["items"].values() if (it.get("brand") or "").strip().lower() == "kapital k"
        ) + sum(1 for r in rows if "Kapital K" in r["title"]),
        "layer_order_in_api": sum(1 for o in gen["outfits"] if o.get("layer_order")),
        "outfits": rows,
    }

    if args.jev:
        api_key = load_dotenv_key("OPENROUTER_API_KEY", repo_root=REPO)
        idxs = pick_subset(rows, args.jev_subset)
        full = {o["outfit_id"]: o["items"] for o in gen["outfits"]}
        jrows = []
        for i in idxs:
            r = rows[i]
            res = jev_score(store, full[r["outfit_id"]], api_key or "")
            res["index"] = i
            res["outfit_id"] = r["outfit_id"]
            res["title"] = r["title"]
            res["rule_valid_wearable"] = r["eval"]["valid_wearable"]
            jrows.append(res)
            print(f"  jev[{i}] ok={res.get('ok')} mean={res.get('mean')} cost={res.get('cost_usd')} lat={res.get('latency_s')} {res.get('error','')}", flush=True)
        ok = [j for j in jrows if j.get("ok")]
        def m(k: str) -> float | None:
            vals = [j[k] for j in ok if j.get(k) is not None]
            return round(sum(vals) / len(vals), 4) if vals else None
        phase_result["jev"] = {
            "subset_indices": idxs,
            "n_requested": len(idxs),
            "n_ok": len(ok),
            "mean_layering_order": m("layering_order"),
            "mean_physical_wearability": m("physical_wearability"),
            "mean_overall_fit_cohesion": m("overall_fit_cohesion"),
            "mean_score": m("mean"),
            "mean_latency_s": m("latency_s"),
            "total_latency_s": round(sum(j.get("latency_s") or 0 for j in ok), 3),
            "total_cost_usd": round(sum(float(j.get("cost_usd") or 0) for j in ok), 6),
            "images_used": sum(j.get("images_used") or 0 for j in ok),
            "ssd_images": sum(j.get("ssd_images") or 0 for j in ok),
            "rows": jrows,
        }

    all_results: dict[str, Any] = {}
    if RESULTS.exists():
        try:
            all_results = json.loads(RESULTS.read_text())
        except json.JSONDecodeError:
            all_results = {}
    all_results[args.phase] = phase_result
    if "before" in all_results and "after" in all_results:
        b, a = all_results["before"], all_results["after"]
        comp: dict[str, Any] = {}
        for k in ("layer_order_violation_rate", "size_mismatch_rate", "valid_wearable_rate", "mean_composer_score"):
            comp[k] = {"before": b["metrics"][k], "after": a["metrics"][k]}
        comp["slot_counts"] = {"before": b["slot_counts"], "after": a["slot_counts"]}
        if "jev" in b and "jev" in a:
            for k in ("mean_layering_order", "mean_physical_wearability", "mean_overall_fit_cohesion", "mean_score", "mean_latency_s", "total_cost_usd"):
                comp["jev_" + k] = {"before": b["jev"][k], "after": a["jev"][k]}
        all_results["comparison"] = comp
    all_results["evaluator"] = {
        "size_rank": "XS=1 S=2 M=3 L=4 XL=5 XXL=6 3XL=7; waist <=28:1, 29-31:2, 32-34:3, 35-37:4, 38-40:5, 41-43:6",
        "layer_tier": "base=tee/shirt/polo; mid=sweater/pullover/light hoodie/CPO/overshirt; outer=jacket/coat or zip/thermal-lined/sherpa/fleece hoodie (listing slug text included)",
        "layer_order_violation": "top tier heavier than outerwear tier, or outer-tier top stacked under outerwear",
        "size_mismatch": "top size rank > outerwear size rank, OR any upper piece > 2 ranks from the bottom",
        "valid_wearable": "no layer-order violation and no size mismatch",
    }
    RESULTS.write_text(json.dumps(all_results, indent=2, ensure_ascii=False))

    mm = phase_result["metrics"]
    print(f"== {args.phase.upper()} == slots={slots['counts']} gen={gen['count']} in {gen_s:.2f}s")
    print(json.dumps(mm, indent=1))
    print("pool combos:", json.dumps(phase_result["pool_combos"]))
    print("kapital_k_labels:", phase_result["kapital_k_labels"], "layer_order_in_api:", phase_result["layer_order_in_api"])
    if "jev" in phase_result:
        print("jev:", json.dumps({k: v for k, v in phase_result["jev"].items() if k != "rows"}))


if __name__ == "__main__":
    main()
