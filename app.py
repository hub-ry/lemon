"""Streamlit UI for Depop Closet: build a shoppable closet from a link."""

import html

import streamlit as st

from aigen import (
    AIGenError,
    cached_result,
    generate_flatlay,
    has_api_key,
    ordered_pieces,
)
from closet import build_closet
from ai_clean import enqueue, get_replacement, replacement_path
from cutout import cache_path, cached_score, get_cutouts, quality_problems
from fitcard import (
    compose,
    label_parts,
    to_data_uri,
    to_png_uri,
    total_price,
)
from outfit import (
    build_styled_outfits,
    outfit_candidates_from_keywords,
    outfit_candidates_from_styles,
)
from pinterest import analyze_board_images, get_board_image_urls
from gallery import ingest_generated_outfits
from profile import (
    delete_closet,
    load_closets,
    load_size_profile,
    load_user_preferences,
    save_closet,
    save_item,
    save_preference,
    save_size_profile,
    save_user_preferences,
)
from sizing import parse_shoe_size

GENDER_OPTIONS = ["Men", "Women", "Unisex"]
STYLE_OPTIONS = [
    "Gorpcore", "Office Siren", "Dark Academia", "Y2K", "Vintage",
    "Streetwear", "Minimalist", "Grunge", "Preppy",
]
FEED_OUTFITS = 10
AI_BATCH = 4

CARD_CSS = """
<style>
.depop-card {
  position: relative;
  aspect-ratio: 3 / 4;
  border-radius: 14px;
  overflow: hidden;
  border: 1px solid rgba(128, 132, 149, 0.25);
  box-shadow: 0 2px 10px rgba(0, 0, 0, 0.08);
}
.depop-card img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
  transition: transform 0.35s ease;
}
.depop-card:hover img { transform: scale(1.06); }
.depop-cat {
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-size: 0.8rem;
  color: #808495;
  margin: 0 0 6px 2px;
}
.depop-title {
  margin-top: 8px;
  font-size: 0.95rem;
}
.depop-cost {
  margin: 2px 0 0 2px;
  font-size: 0.9rem;
  font-weight: 600;
}
.depop-link { text-decoration: none; }
.closet-meta {
  color: #808495;
  font-size: 0.92rem;
  margin: 2px 0 10px;
}
.closet-price {
  font-size: 1.45rem;
  font-weight: 700;
  margin: 0 0 10px;
}
.closet-piece {
  color: #808495;
  font-size: 0.85rem;
  margin: -4px 0 10px;
}
.fit-frame {
  position: relative;
  aspect-ratio: 9 / 16;
  background: #fff;
  border-radius: 10px;
  overflow: hidden;
  border: 1px solid rgba(128, 132, 149, 0.18);
}
.fit-frame img { width: 100%; height: 100%; display: block; }
.fit-zone { position: absolute; inset: 0; pointer-events: none; }
.fit-piece, .fit-catch {
  position: absolute; display: block; pointer-events: auto;
  left: var(--x); top: var(--y); width: var(--w); height: var(--h);
  transition: left 0.55s cubic-bezier(.22,.9,.25,1), top 0.55s cubic-bezier(.22,.9,.25,1),
    width 0.55s cubic-bezier(.22,.9,.25,1), height 0.55s cubic-bezier(.22,.9,.25,1),
    opacity 0.35s ease;
}
.fit-catch { z-index: 2; }
.fit-piece img { width: 100%; height: 100%; display: block; }
.fit-piece.fit-top { opacity: 0; }
.fit-zone:hover .fit-piece, .fit-zone:hover .fit-catch {
  left: var(--sx); top: var(--sy); width: var(--sw); height: var(--sh);
}
.fit-zone:hover .fit-piece.fit-top { opacity: 1; }
.fit-layered {
  color: #808495; font-size: 0.72rem; font-weight: 700;
  letter-spacing: 0.08em; margin-left: 8px;
}
.fit-hot { position: absolute; display: block; border-radius: 8px; }
.fit-hot:hover { background: rgba(17, 17, 17, 0.04); }
.fit-head, .fit-brand, .fit-meta, .fit-slot {
  font-family: "Arial Narrow", "Helvetica Neue Condensed", "Roboto Condensed",
    "Oswald", "Avenir Next Condensed", sans-serif;
  font-stretch: condensed;
  text-transform: uppercase;
}
.fit-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-weight: 800;
  font-size: 1.05rem;
  letter-spacing: 0.04em;
  margin: 2px 0 12px;
}
.fit-total {
  background: #111;
  color: #fff;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.95rem;
}
.fit-label { margin: 6px 0 2px; }
.fit-ai {
  margin-left: 6px; padding: 1px 6px; border-radius: 999px;
  background: #eef2ff; color: #4338ca; font-size: 0.62rem;
  letter-spacing: 0.04em; text-transform: none; vertical-align: middle;
}
.fit-label a { text-decoration: none; color: inherit; }
.fit-slot {
  color: #808495;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.1em;
}
.fit-brand {
  display: inline-block;
  background: #111;
  color: #fff;
  font-weight: 800;
  font-size: 0.92rem;
  letter-spacing: 0.03em;
  padding: 2px 8px;
  border-radius: 4px;
  margin: 2px 0 3px;
}
.fit-meta { font-weight: 700; font-size: 0.88rem; letter-spacing: 0.03em; }
.fit-meta s { color: #9aa0ad; font-weight: 600; margin-left: 4px; }
.fit-dot { color: #c3c6cf; margin: 0 5px; }
.fit-title {
  color: #808495;
  font-size: 0.78rem;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
</style>
"""


def item_card(category: str, item: dict, show_category: bool = True) -> str:
    """HTML card: photo, then title and one brand/size/price line.
    Clicking opens the listing."""
    title = html.escape(item.get("title") or category)
    image = html.escape(item.get("image_url") or "", quote=True)
    url = html.escape(item.get("url") or "#", quote=True)
    label = (
        f'<p class="depop-cat">{html.escape(category.capitalize())}</p>'
        if show_category and category else ""
    )
    parts = label_parts(item)
    meta = [html.escape(parts[key]) for key in ("brand", "size") if parts[key]]
    if parts["price"]:
        price = html.escape(parts["price"])
        if parts["original_price"]:
            price += f" <s>{html.escape(parts['original_price'])}</s>"
        meta.append(price)
    cost = (
        f'<p class="depop-cost">{" · ".join(meta)}</p>' if meta else ""
    )
    return (
        f"{label}"
        f'<a class="depop-link" href="{url}" target="_blank" rel="noopener">'
        f'<div class="depop-card">'
        f'<img src="{image}" alt="{title}" loading="lazy" />'
        f"</div></a>"
        f'<p class="depop-title">{title}</p>'
        f"{cost}"
    )

SLOT_NAMES = {
    "top": "Top", "layer": "Layer", "bottom": "Bottoms", "shoes": "Shoes",
}


def _cutout_kind(slot: str) -> str:
    """Shoes get box/hand cleanup; bottoms get floor-wedge cleanup."""
    return {"shoes": "shoes", "bottom": "bottoms"}.get(slot, "garment")


def ai_cleaned_slots(outfit: dict) -> tuple[str, ...]:
    """Slots whose cutout failed the quality checks and have an
    AI-cleaned replacement ready. Failing pieces without one are queued
    for regeneration and keep their listing-photo cutout meanwhile."""
    slots = []
    for slot, item in outfit["outfit"].items():
        url = item.get("image_url")
        if not url:
            continue
        kind = _cutout_kind(slot)
        if cache_path(url, kind=kind).exists():
            problems = quality_problems(cached_score(url, kind=kind), kind)
        else:
            # Background removal failed outright (nothing worth keeping),
            # so the card is showing the raw listing photo.
            problems = ["failed"]
        if not problems:
            continue
        if replacement_path(url).exists():
            slots.append(slot)
        else:
            enqueue(url, kind, problems)
    return tuple(slots)


@st.cache_data(show_spinner=False, max_entries=200)
def fit_card_image(
    pieces: tuple[tuple[str, str], ...],
    ai_slots: tuple[str, ...] = (),
) -> tuple[str, dict, list[dict]]:
    """For ((slot, image_url), ...): data URI of the composed flat lay,
    each piece's hotspot box, and the layered stack (top under layer) as
    PNG data URIs with their flat-lay and clothesline boxes. Cutouts come
    from the disk cache."""
    cutouts = get_cutouts({url: _cutout_kind(slot) for slot, url in pieces})
    chosen = {slot: cutouts.get(url) for slot, url in pieces}
    for slot, url in pieces:
        if slot in ai_slots:
            replacement = get_replacement(url)
            if replacement is not None:
                chosen[slot] = (replacement, True)
    card, placed, stack = compose(chosen)
    stack_out = [
        {"slot": p["slot"], "uri": to_png_uri(p["image"]),
         "rect": p["rect"], "split": p["split"]}
        for p in stack
    ]
    return to_data_uri(card), placed, stack_out


def _box_vars(prefix: str, box) -> str:
    x0, y0, x1, y1 = box
    return (
        f"--{prefix}x:{x0 * 100:.2f}%;--{prefix}y:{y0 * 100:.2f}%;"
        f"--{prefix}w:{(x1 - x0) * 100:.2f}%;--{prefix}h:{(y1 - y0) * 100:.2f}%;"
    )


def prepare_cutouts(outfits: list[dict]) -> None:
    """Cut out every uncached photo in the feed in one concurrent batch."""
    kinds = {
        item.get("image_url"): _cutout_kind(slot)
        for outfit in outfits
        for slot, item in outfit["outfit"].items()
        if item.get("image_url")
    }
    missing = {
        url: kind for url, kind in kinds.items()
        if not cache_path(url, kind=kind).exists()
    }
    if missing:
        with st.spinner(f"Cutting out {len(missing)} pieces..."):
            get_cutouts(missing)


def fit_frame_html(outfit: dict) -> str:
    """The flat-lay image with a clickable hotspot over each piece. A
    top + layer stack is drawn as separate cutouts over the image: at rest
    only the outer garment shows; hovering slides it aside so the outer
    and inner pieces sit side by side, and they slide back on mouse-out."""
    pieces = tuple(
        (slot, item.get("image_url") or "")
        for slot, item in outfit["outfit"].items()
    )
    uri, placed, stack = fit_card_image(pieces, ai_cleaned_slots(outfit))
    stacked = {piece["slot"] for piece in stack}
    hotspots = []
    for slot, (x0, y0, x1, y1) in placed.items():
        if slot in stacked:
            continue
        item = outfit["outfit"][slot]
        url = html.escape(item.get("url") or "#", quote=True)
        title = html.escape(item.get("title") or slot, quote=True)
        hotspots.append(
            f'<a class="fit-hot" href="{url}" target="_blank" rel="noopener" '
            f'title="{title}" style="left:{x0 * 100:.2f}%;top:{y0 * 100:.2f}%;'
            f'width:{(x1 - x0) * 100:.2f}%;height:{(y1 - y0) * 100:.2f}%"></a>'
        )
    zone = ""
    if stack:
        outer = stack[-1]
        sx0 = min(p["split"][0] for p in stack)
        sy0 = min(p["split"][1] for p in stack)
        sx1 = max(p["split"][2] for p in stack)
        sy1 = max(p["split"][3] for p in stack)
        layers_html = []
        for order, piece in enumerate(stack):
            item = outfit["outfit"][piece["slot"]]
            url = html.escape(item.get("url") or "#", quote=True)
            title = html.escape(item.get("title") or piece["slot"], quote=True)
            layers_html.append(
                f'<a class="fit-piece fit-{piece["slot"]}" href="{url}" '
                f'target="_blank" rel="noopener" title="{title}" style="'
                f'{_box_vars("", piece["rect"])}{_box_vars("s", piece["split"])}'
                f'z-index:{3 + order}">'
                f'<img src="{piece["uri"]}" alt="{title}" /></a>'
            )
        # The catcher keeps the hover alive while the outer garment
        # slides out from under the cursor.
        catcher = (
            f'<div class="fit-catch" style="{_box_vars("", outer["rect"])}'
            f'{_box_vars("s", (sx0, sy0, sx1, sy1))}"></div>'
        )
        zone = f'<div class="fit-zone">{catcher}{"".join(layers_html)}</div>'
    return (
        f'<div class="fit-frame"><img class="fit-base" src="{uri}" '
        f'alt="Outfit flat lay" />{"".join(hotspots)}{zone}</div>'
    )


def piece_label_html(slot: str, item: dict, ai_cleaned: bool = False) -> str:
    """Bold condensed label: slot, brand chip, size and price, title. An
    AI-cleaned piece gets a small badge so the image isn't mistaken for
    the seller's photo."""
    parts = label_parts(item)
    url = html.escape(item.get("url") or "#", quote=True)
    brand = html.escape(parts["brand"] or "?")
    meta = []
    if parts["size"]:
        meta.append(f"Size {html.escape(parts['size'])}")
    if parts["price"]:
        price = html.escape(parts["price"])
        if parts["original_price"]:
            price += f"<s>{html.escape(parts['original_price'])}</s>"
        meta.append(price)
    meta_html = '<span class="fit-dot">·</span>'.join(meta)
    title = html.escape(item.get("title") or "")
    badge = (
        '<span class="fit-ai" title="Listing photo was unusable; this image '
        'is an AI-generated clean shot of the same item">AI-cleaned</span>'
        if ai_cleaned else ""
    )
    return (
        f'<div class="fit-label"><a href="{url}" target="_blank" rel="noopener">'
        f'<div class="fit-slot">{html.escape(SLOT_NAMES.get(slot, slot))}{badge}</div>'
        f'<div class="fit-brand">{brand}</div>'
        f'<div class="fit-meta">{meta_html}</div>'
        f'<div class="fit-title">{title}</div></a></div>'
    )


def render_fit_card(index: int, outfit: dict) -> None:
    items = list(outfit["outfit"].values())
    total = total_price(items)
    with st.container(border=True):
        image_col, info_col = st.columns([1.05, 1], gap="medium")
        with image_col:
            st.html(fit_frame_html(outfit))
        with info_col:
            total_html = (
                f'<span class="fit-total">{html.escape(total)}</span>'
                if total else ""
            )
            layered = (
                '<span class="fit-layered">Layered · hover to split</span>'
                if "layer" in outfit["outfit"] else ""
            )
            formula = html.escape(outfit.get("formula") or "")
            formula_html = (
                f'<span class="fit-layered">{formula}</span>' if formula else ""
            )
            st.html(
                f'<div class="fit-head"><span>Fit {index + 1:02d}{layered}'
                f"{formula_html}</span>{total_html}</div>"
            )
            if outfit.get("price_warning"):
                st.warning(outfit["price_warning"])
            cleaned = set(ai_cleaned_slots(outfit))
            for category, item in outfit["outfit"].items():
                st.html(piece_label_html(category, item, category in cleaned))
                if st.button(
                    "❤️ Save",
                    key=f"save_{index}_{category}",
                    width="content",
                ):
                    save_item(item)
                    st.toast("Item Saved!")


def _seed_panel(seed: dict) -> None:
    """Hero row for the Depop listing a closet was built around."""
    title = seed.get("title") or ""
    title_html = html.escape(title)
    image = html.escape(seed.get("image_url") or "", quote=True)
    url = html.escape(seed.get("url") or "#", quote=True)
    meta = " · ".join(
        part for part in (
            seed.get("brand"), seed.get("category"), seed.get("colour")
        ) if part
    )
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.html(
            f'<a class="depop-link" href="{url}" target="_blank" rel="noopener">'
            f'<div class="depop-card"><img src="{image}" alt="{title_html}" /></div>'
            f"</a>"
        )
    with right:
        st.subheader(title)
        if meta:
            st.html(f'<p class="closet-meta">{html.escape(meta)}</p>')
        if seed.get("price"):
            st.html(
                f'<p class="closet-price">{html.escape(seed["price"])}</p>'
            )
        st.markdown(f"[View the listing on Depop]({url})")
        if seed.get("seller"):
            st.caption(f"Sold by @{seed['seller']}")


def _image_panel(closet: dict) -> None:
    """Hero row for a closet matched from a photo."""
    title = closet.get("title") or "Closet from photo"
    title_html = html.escape(title)
    image = html.escape(closet.get("image_url") or "", quote=True)
    source = html.escape(closet.get("source_url") or "#", quote=True)
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.html(
            f'<a class="depop-link" href="{source}" target="_blank" rel="noopener">'
            f'<div class="depop-card"><img src="{image}" alt="{title_html}" /></div>'
            f"</a>"
        )
    with right:
        st.subheader(title)
        st.html('<p class="closet-meta">Matched from your photo</p>')
        st.caption(
            f"{len(closet.get('sections', []))} piece types, "
            f"{closet.get('item_count', 0)} listings found."
        )
        st.markdown(f"[Open the source photo]({source})")


def render_section(section: dict) -> None:
    st.markdown(f"#### {section['label']}")
    if section.get("subtitle"):
        st.html(
            f'<p class="closet-piece">{html.escape(section["subtitle"])}</p>'
        )
    items = section.get("items") or []
    if not items:
        st.caption("No matches found for this piece.")
        return
    for start in range(0, len(items), 3):
        row = st.columns(3)
        for column, item in zip(row, items[start:start + 3]):
            with column:
                st.html(item_card("", item, show_category=False))


def render_closet(closet: dict) -> None:
    if closet.get("seed"):
        _seed_panel(closet["seed"])
    else:
        _image_panel(closet)
    st.markdown(
        f"### Your closet · {closet.get('item_count', 0)} pieces"
    )
    for section in closet.get("sections", []):
        render_section(section)
    st.divider()


def render_saved_closets() -> None:
    closets = load_closets()
    if not closets:
        return
    with st.expander(f"My closets ({len(closets)})"):
        for row in closets:
            thumb, details, open_col, delete_col = st.columns(
                [1, 5, 1, 1]
            )
            with thumb:
                if row.get("image_url"):
                    st.image(row["image_url"], width=64)
            with details:
                st.html(
                    f"<p><strong>{html.escape(row['title'])}</strong></p>"
                )
                pieces = row["closet"].get("item_count", 0)
                st.caption(
                    f"{row['source_type'].title()} · {row['timestamp'][:10]} "
                    f"· {pieces} pieces"
                )
            with open_col:
                if st.button(
                    "Open", key=f"open_closet_{row['id']}", width="stretch"
                ):
                    st.session_state["closet_result"] = row["closet"]
                    st.rerun()
            with delete_col:
                if st.button(
                    "Delete", key=f"delete_closet_{row['id']}", width="stretch"
                ):
                    delete_closet(row["id"])
                    current = st.session_state.get("closet_result") or {}
                    if current.get("source_url") == row["source_url"]:
                        st.session_state.pop("closet_result", None)
                    st.rerun()


def render_closet_tab() -> None:
    st.subheader("Build a closet from a link")
    st.caption(
        "Paste a Depop listing or any outfit photo. The closet pairs the "
        "pieces with real Depop finds, ready to shop."
    )
    with st.form("closet_form"):
        link = st.text_input(
            "Link",
            placeholder=(
                "https://www.depop.com/products/... or "
                "https://example.com/outfit.jpg"
            ),
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button(
            "Build closet", width="stretch", type="primary"
        )

    if submitted:
        if not link.strip():
            st.warning("Paste a Depop listing or image link first.")
        else:
            try:
                with st.status("Building your closet...", expanded=True) as status:
                    status.write(
                        "Reading the link and finding pieces. This can take "
                        "up to 30 seconds."
                    )
                    result = build_closet(link.strip())
                    save_closet(result)
                    st.session_state["closet_result"] = result
                    status.update(
                        label=f"Closet ready · {result['item_count']} pieces",
                        state="complete",
                        expanded=False,
                    )
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                print(f"[closet] build failed: {type(exc).__name__}: {exc}")
                st.error(
                    "Couldn't read that link. Depop may be blocking "
                    "requests, or the headless browser dropped. Try again."
                )

    closet = st.session_state.get("closet_result")
    if closet is None:
        # Returning visitors should land on their latest closet instead
        # of an empty form.
        saved = load_closets()
        if saved:
            closet = saved[0]["closet"]
    if closet:
        render_closet(closet)
    else:
        st.info(
            "Start with a Depop listing for a piece you love, or a photo of "
            "a full outfit. The result is saved under My closets."
        )

    render_saved_closets()


def render_outfits() -> None:
    st.subheader("Generate outfits from styles or a Pinterest board")
    saved = load_user_preferences()
    default_gender = (
        saved["gender"] if saved["gender"] in GENDER_OPTIONS else GENDER_OPTIONS[0]
    )

    gender = st.radio(
        "Gender",
        GENDER_OPTIONS,
        index=GENDER_OPTIONS.index(default_gender),
        horizontal=True,
    )
    size_profile = load_size_profile()
    tops = "/".join(size_profile["top_sizes"])
    st.caption(
        f"Size filter: tops {tops}, pants {size_profile['pant_waist']}/"
        f"{size_profile['pant_length']} (waist 33–35 accepted). "
        "Unknown sizes stay in play with a small penalty."
    )
    shoe_in = st.text_input(
        "Your shoe size (US)",
        value=(
            "" if size_profile["shoe_size"] is None
            else f"{size_profile['shoe_size']:g}"
        ),
        placeholder="Optional — leave blank to skip a shoe-size filter",
    )
    parsed_shoe = parse_shoe_size(shoe_in) if shoe_in.strip() else None
    if shoe_in.strip() and parsed_shoe is None:
        st.caption("Couldn't read that size. Try a number like 11 or 11.5.")
    elif not shoe_in.strip() and size_profile["shoe_size"] is not None:
        save_size_profile(clear_shoe=True)
    elif parsed_shoe is not None and parsed_shoe != size_profile["shoe_size"]:
        save_size_profile(shoe_size=parsed_shoe)
    input_method = st.radio(
        "Input Method",
        ["Preset Styles", "Pinterest Board"],
        horizontal=True,
    )
    styles: list[str] = []
    board_url = ""
    if input_method == "Preset Styles":
        saved_styles = [s for s in saved["styles"] if s in STYLE_OPTIONS]
        styles = st.multiselect(
            "Pick your styles",
            STYLE_OPTIONS,
            default=saved_styles,
        )
    else:
        board_url = st.text_input(
            "Pinterest Board URL",
            placeholder="https://www.pinterest.com/username/board-name/",
        )
    gen_col, reroll_col = st.columns(2)
    generate = gen_col.button("Generate Outfit", width="stretch")
    # During the Generate rerun the outfits are not in session state yet, so
    # treat a just-clicked Generate as having outfits for the disabled state.
    reroll = reroll_col.button(
        "🔄 Re-roll Outfit",
        width="stretch",
        disabled=(
            "outfits" not in st.session_state and not generate
        ) or (st.session_state.get("exhausted", False) and not generate),
    )

    if generate or reroll:
        if input_method == "Preset Styles" and not styles:
            st.warning("Pick at least one style to generate outfits.")
        elif input_method == "Pinterest Board" and not board_url.strip():
            st.warning("Enter a Pinterest board URL to generate outfits.")
        else:
            pool_key = (
                input_method,
                gender,
                tuple(styles) if input_method == "Preset Styles"
                else board_url.strip(),
            )
            # Generate always starts a fresh search. Re-roll reuses the
            # cached pool unless the user changed the inputs.
            if generate or st.session_state.get("pool_key") != pool_key:
                with st.status("Searching Depop...", expanded=True) as status:
                    def on_progress(message: str) -> None:
                        status.write(message)
                        status.update(label=message, state="running")

                    if input_method == "Preset Styles":
                        keywords = styles
                        pool = outfit_candidates_from_styles(
                            gender=gender,
                            styles=styles,
                            on_progress=on_progress,
                        )
                    else:
                        try:
                            on_progress("Reading the Pinterest board...")
                            image_urls = get_board_image_urls(board_url.strip())
                            keywords = analyze_board_images(image_urls)
                        except Exception:
                            keywords = []
                        if len(keywords) < 2:
                            st.warning(
                                "Pinterest extraction failed. Falling back "
                                "to default search terms."
                            )
                            keywords = ["vintage clothing"]
                        pool = outfit_candidates_from_keywords(
                            gender=gender,
                            keywords=keywords,
                            on_progress=on_progress,
                        )
                        if any(len(items) < 3 for items in pool.values()):
                            st.warning(
                                "Pinterest search returned too few items. "
                                "Falling back to default search terms."
                            )
                            keywords = ["vintage clothing"]
                            pool = outfit_candidates_from_keywords(
                                gender=gender,
                                keywords=keywords,
                                on_progress=on_progress,
                            )
                    status.update(label="Search complete", state="complete")

                save_user_preferences(gender, keywords)
                # Scoring reads the generic likes key, so feed the terms in.
                save_preference("likes", [kw.lower() for kw in keywords])
                st.session_state["pool"] = pool
                st.session_state["pool_key"] = pool_key
                st.session_state["keywords"] = keywords
                st.session_state["seen_urls"] = set()
                st.session_state["exhausted"] = False
            else:
                keywords = st.session_state["keywords"]
            with st.status("Assembling outfits...", expanded=True) as status:
                status.write("Picking and ranking outfits...")
                outfits = build_styled_outfits(
                    st.session_state["pool"],
                    keywords,
                    st.session_state["seen_urls"],
                    FEED_OUTFITS,
                )
                if outfits:
                    status.update(label="Outfits ready", state="complete")
                else:
                    status.update(label="No outfits left to show", state="complete")
            if not outfits:
                st.session_state["exhausted"] = True
                st.session_state["outfits"] = []
                st.rerun()
            else:
                st.session_state["exhausted"] = False
                st.session_state["outfits"] = outfits

    outfits = st.session_state.get("outfits")
    if outfits:
        st.subheader("Your outfits")
        prepare_cutouts(outfits)
        added = ingest_generated_outfits(
            outfits, st.session_state.get("keywords") or styles
        )
        if added:
            st.caption(
                f"Added {len(added)} fit(s) to the Gallery. "
                "Open that tab to vote thumbs up or down."
            )
        with st.container(height=900):
            for index, outfit in enumerate(outfits):
                render_fit_card(index, outfit)

    if st.session_state.get("exhausted"):
        st.info("No more outfits passed the size and stylist filters for this search.")


def render_fits_tab() -> None:
    """Test batch: Grok Imagine renders the first few generator outfits
    as kts.fitz-style flat lays, using the real listing photos as
    references. Renders are cached on disk, keyed by listing URLs."""
    st.subheader("Fits · AI flat-lay previews")
    st.caption(
        "Test batch. Grok Imagine re-draws the first outfits from the "
        "Outfit generator as one clean flat lay, using the real Depop "
        "photos as references. Shop the real listings below each image."
    )
    outfits = (st.session_state.get("outfits") or [])[:AI_BATCH]
    if not outfits:
        st.info("Generate outfits in the Outfit generator tab first.")
        return
    batch = [ordered_pieces(outfit["outfit"]) for outfit in outfits]
    key_ok = has_api_key()
    if not key_ok:
        st.warning(
            "XAI_API_KEY isn't set in the repo .env, so new previews can't "
            "be generated. Cached previews still show."
        )
    missing = [i for i, pieces in enumerate(batch) if cached_result(pieces) is None]
    if st.button(
        f"Generate {len(missing)} AI preview(s)",
        disabled=not key_ok or not missing,
        type="primary",
    ):
        from concurrent.futures import ThreadPoolExecutor

        def run(index):
            try:
                return index, generate_flatlay(batch[index]), None
            except AIGenError as exc:
                return index, None, str(exc)

        with st.spinner("Rendering flat lays with Grok Imagine..."):
            with ThreadPoolExecutor(max_workers=4) as pool:
                for index, _, error in pool.map(run, missing):
                    if error:
                        st.error(f"Fit {index + 1:02d}: {error}")

    for start in range(0, len(batch), 2):
        row = st.columns(2, gap="large")
        for column, index in zip(row, range(start, start + 2)):
            if index >= len(batch):
                continue
            pieces = batch[index]
            result = cached_result(pieces)
            with column:
                total = total_price([item for _, item in pieces])
                st.html(
                    f'<div class="fit-head"><span>Fit {index + 1:02d}</span>'
                    + (f'<span class="fit-total">{html.escape(total)}</span>'
                       if total else "")
                    + "</div>"
                )
                if result:
                    st.image(result["path"], width="stretch")
                    cost = result.get("cost_usd")
                    note = "AI-generated preview"
                    if cost is not None:
                        note += f" · ${cost:.3f}"
                    st.caption(note)
                else:
                    st.html(
                        '<div class="fit-frame" style="display:flex;'
                        'align-items:center;justify-content:center;'
                        'color:#9aa0ad">Not generated yet</div>'
                    )
                for slot, item in pieces:
                    st.html(piece_label_html(slot, item))


def main() -> None:
    st.set_page_config(page_title="Depop Closet", page_icon="🧥")
    st.title("Depop Closet")
    st.caption(
        "Paste a Depop listing or an outfit photo. Turn it into a closet "
        "you can shop."
    )
    st.html(CARD_CSS)

    closet_tab, generator_tab, fits_tab, gallery_tab = st.tabs(
        ["Closet", "Outfit generator", "Fits", "Gallery"]
    )
    with closet_tab:
        render_closet_tab()
    with generator_tab:
        render_outfits()
    with fits_tab:
        render_fits_tab()
    with gallery_tab:
        import gallery
        gallery.render()


if __name__ == "__main__":
    main()
