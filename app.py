"""Streamlit UI for Depop Closet: build a shoppable closet from a link."""

import html

import streamlit as st

from closet import build_closet
from outfit import (
    build_styled_outfits,
    outfit_candidates_from_keywords,
    outfit_candidates_from_styles,
)
from pinterest import analyze_board_images, get_board_image_urls
from profile import (
    delete_closet,
    load_closets,
    load_user_preferences,
    save_closet,
    save_item,
    save_preference,
    save_user_preferences,
)

GENDER_OPTIONS = ["Men", "Women", "Unisex"]
STYLE_OPTIONS = [
    "Gorpcore", "Office Siren", "Dark Academia", "Y2K", "Vintage",
    "Streetwear", "Minimalist", "Grunge", "Preppy",
]
FEED_OUTFITS = 10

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
.depop-overlay {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  background: rgba(17, 17, 17, 0.55);
  opacity: 0;
  transition: opacity 0.25s ease;
}
.depop-card:hover .depop-overlay { opacity: 1; }
.depop-price {
  color: #fff;
  font-weight: 600;
  font-size: 1.05rem;
  padding: 6px 14px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.18);
  backdrop-filter: blur(4px);
}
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
</style>
"""


def item_card(category: str, item: dict, show_category: bool = True) -> str:
    """HTML card with a hover price overlay; clicking opens the listing."""
    title = html.escape(item.get("title") or category)
    price = html.escape(item.get("price") or "")
    image = html.escape(item.get("image_url") or "", quote=True)
    url = html.escape(item.get("url") or "#", quote=True)
    label = (
        f'<p class="depop-cat">{html.escape(category.capitalize())}</p>'
        if show_category and category else ""
    )
    overlay = (
        f'<div class="depop-overlay">'
        f'<span class="depop-price">{price}</span></div>'
        if price else ""
    )
    cost = f'<p class="depop-cost">{price}</p>' if price else ""
    return (
        f"{label}"
        f'<a class="depop-link" href="{url}" target="_blank" rel="noopener">'
        f'<div class="depop-card">'
        f'<img src="{image}" alt="{title}" loading="lazy" />'
        f"{overlay}"
        f"</div></a>"
        f'<p class="depop-title">{title}</p>'
        f"{cost}"
    )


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
                with st.spinner("Searching Depop..."):
                    if input_method == "Preset Styles":
                        keywords = styles
                        pool = outfit_candidates_from_styles(
                            gender=gender, styles=styles
                        )
                    else:
                        try:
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
                            gender=gender, keywords=keywords
                        )
                        if any(len(items) < 3 for items in pool.values()):
                            st.warning(
                                "Pinterest search returned too few items. "
                                "Falling back to default search terms."
                            )
                            keywords = ["vintage clothing"]
                            pool = outfit_candidates_from_keywords(
                                gender=gender, keywords=keywords
                            )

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
            outfits = build_styled_outfits(
                st.session_state["pool"],
                keywords,
                st.session_state["seen_urls"],
                FEED_OUTFITS,
            )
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
        with st.container(height=800):
            for index, outfit in enumerate(outfits):
                row = st.columns(3)
                for column, (category, item) in zip(row, outfit["outfit"].items()):
                    with column:
                        st.html(item_card(category, item))
                        if st.button(
                            "❤️ Save",
                            key=f"save_{index}_{category}",
                            width="stretch",
                        ):
                            save_item(item)
                            st.toast("Item Saved!")

    if st.session_state.get("exhausted"):
        st.info("You've seen all available outfits for this search.")


def main() -> None:
    st.set_page_config(page_title="Depop Closet", page_icon="🧥")
    st.title("Depop Closet")
    st.caption(
        "Paste a Depop listing or an outfit photo. Turn it into a closet "
        "you can shop."
    )
    st.html(CARD_CSS)

    closet_tab, generator_tab = st.tabs(["Closet", "Outfit generator"])
    with closet_tab:
        render_closet_tab()
    with generator_tab:
        render_outfits()


if __name__ == "__main__":
    main()
