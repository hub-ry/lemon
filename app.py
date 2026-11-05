"""Streamlit UI for the Depop outfit generator."""

import html

import streamlit as st

from outfit import (
    build_styled_outfits,
    outfit_candidates_from_keywords,
    outfit_candidates_from_styles,
)
from pinterest import analyze_board_images, get_board_image_urls
from profile import (
    load_user_preferences,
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
  color: #262730;
}
.depop-link { text-decoration: none; }
</style>
"""


def item_card(category: str, item: dict) -> str:
    """HTML card with a hover price overlay; clicking opens the listing."""
    title = html.escape(item.get("title") or category)
    price = html.escape(item.get("price") or "")
    image = html.escape(item.get("image_url") or "", quote=True)
    url = html.escape(item.get("url") or "#", quote=True)
    return (
        f'<p class="depop-cat">{html.escape(category.capitalize())}</p>'
        f'<a class="depop-link" href="{url}" target="_blank" rel="noopener">'
        f'<div class="depop-card">'
        f'<img src="{image}" alt="{title}" />'
        f'<div class="depop-overlay"><span class="depop-price">{price}</span></div>'
        f"</div></a>"
        f'<p class="depop-title">{title}</p>'
    )


def main() -> None:
    st.set_page_config(page_title="Depop Outfit Generator", page_icon="👖")
    st.title("Depop Outfit Generator")
    st.markdown(CARD_CSS, unsafe_allow_html=True)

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
                        st.markdown(item_card(category, item), unsafe_allow_html=True)
                        if st.button(
                            "❤️ Save",
                            key=f"save_{index}_{category}",
                            width="stretch",
                        ):
                            save_item(item)
                            st.toast("Item Saved!")

    if st.session_state.get("exhausted"):
        st.info("You've seen all available outfits for this search.")


if __name__ == "__main__":
    main()
