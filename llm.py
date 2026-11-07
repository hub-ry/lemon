"""Shared vision client selection: DeepSeek Flash first, XAI as fallback."""

import os
from pathlib import Path

from openai import OpenAI

DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"
DEFAULT_XAI_MODEL = "grok-4.7"

_ENV_PATH = Path(__file__).with_name(".env")
_LOADED = False


def load_dotenv() -> None:
    """Load the repo .env into os.environ once; real env vars win."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    if not _ENV_PATH.exists():
        return
    for line in _ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_vision_client() -> tuple[OpenAI | None, str | None]:
    """One vision client for the active provider, or (None, None).

    VISION_PROVIDER=deepseek|xai forces a provider; otherwise DeepSeek
    wins when its key is set and XAI is the fallback.
    """
    load_dotenv()
    provider = os.environ.get("VISION_PROVIDER", "").strip().lower()
    deepseek_key = os.environ.get("DEEPSEEK_API_KEY")
    xai_key = os.environ.get("XAI_API_KEY")
    if provider not in {"deepseek", "xai"}:
        provider = "deepseek" if deepseek_key else ("xai" if xai_key else "")
    if provider == "deepseek" and deepseek_key:
        client = OpenAI(api_key=deepseek_key, base_url="https://api.deepseek.com")
        model = os.environ.get("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL)
        return client, model
    if provider == "xai" and xai_key:
        client = OpenAI(api_key=xai_key, base_url="https://api.x.ai/v1")
        model = os.environ.get("XAI_VISION_MODEL", DEFAULT_XAI_MODEL)
        return client, model
    return None, None
