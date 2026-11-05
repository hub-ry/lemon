"""Fetch image URLs from a Pinterest board and turn them into search keywords."""

import base64
import json
import os
import random
import re
import sys

import requests
from bs4 import BeautifulSoup
from openai import OpenAI

# Reuse the stealth-configured persistent browser from the scraper.
from search import _BROWSER_LOCK, USER_AGENTS, get_healthy_browser

# Pin photos live under a size bucket or /originals/; UI icons do not.
PIN_IMAGE_RE = re.compile(r"i\.pinimg\.com/(?:\d+x|originals)/")

ANALYSIS_PROMPT = (
    "You are an expert fashion buyer. Look at these outfit images. "
    "Extract exactly 3 specific clothing item search queries that a user "
    'could type into Depop to find these exact items. Focus on item types '
    '(e.g., "oversized wool overcoat", "chunky leather boots", "straight '
    'leg vintage jeans") rather than aesthetics or colors. Do not use the '
    'word "Pinterest", "photo", or "style". Return a JSON list of 3 strings.'
)

DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"
DEFAULT_XAI_MODEL = "grok-4.7"


def get_board_image_urls(board_url: str, limit: int = 5) -> list[str]:
    """Load a board page and return the first `limit` pin image URLs."""
    with _BROWSER_LOCK:
        browser = get_healthy_browser()
        page = browser.new_page(
            user_agent=random.choice(USER_AGENTS),
            viewport={"width": 1440, "height": 900},
        )
        try:
            page.goto(board_url, wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(6000)  # let the pin grid render
            html = page.content()
        finally:
            page.close()

    soup = BeautifulSoup(html, "html.parser")
    urls: list[str] = []
    for img in soup.find_all("img"):
        src = img.get("src")
        if src and PIN_IMAGE_RE.search(src) and src not in urls:
            urls.append(src)
        if len(urls) == limit:
            break
    return urls


def _parse_keywords(raw: str) -> list[str]:
    """Pull up to 5 keyword strings out of a model reply, JSON or prose."""
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                keywords = [str(item).strip() for item in parsed if str(item).strip()]
                return keywords[:5]
        except json.JSONDecodeError:
            pass
    lines = [line.strip(" -*\"'\t") for line in raw.splitlines()]
    return [line for line in lines if line][:5]


def _image_data_url(url: str) -> str:
    """Download an image and encode it inline; API servers often cannot
    fetch CDN images directly."""
    response = requests.get(
        url, timeout=60, headers={"User-Agent": USER_AGENTS[0]}
    )
    response.raise_for_status()
    mime = response.headers.get("Content-Type", "image/jpeg").split(";")[0]
    encoded = base64.b64encode(response.content).decode()
    return f"data:{mime};base64,{encoded}"


def analyze_board_images(image_urls: list[str]) -> list[str]:
    """Ask a vision model to turn the board images into 3 Depop queries."""
    content: list[dict] = [{"type": "text", "text": ANALYSIS_PROMPT}]
    content += [
        {"type": "image_url", "image_url": {"url": _image_data_url(url)}}
        for url in image_urls
    ]

    xai_key = os.environ.get("XAI_API_KEY")
    deepseek_key = os.environ.get("DEEPSEEK_API_KEY")
    if xai_key:
        client = OpenAI(api_key=xai_key, base_url="https://api.x.ai/v1")
        model = os.environ.get("XAI_VISION_MODEL", DEFAULT_XAI_MODEL)
    elif deepseek_key:
        client = OpenAI(api_key=deepseek_key, base_url="https://api.deepseek.com")
        model = os.environ.get("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL)
    else:
        raise RuntimeError(
            "No vision API key found. Set DEEPSEEK_API_KEY or XAI_API_KEY."
        )

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        max_tokens=4000,
        timeout=120,
    )
    return _parse_keywords(response.choices[0].message.content or "")


if __name__ == "__main__":
    board = sys.argv[1] if len(sys.argv) > 1 else ""
    if not board:
        raise SystemExit("usage: python pinterest.py <board-url>")
    for url in get_board_image_urls(board):
        print(url)
