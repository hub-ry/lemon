"""Keep model loading offline. Report an explicit opt-in download on a cache miss."""
from collections.abc import Iterator
from contextlib import contextmanager

SIGLIP_REPO = 'timm/ViT-B-16-SigLIP'
WEIGHTS = 'open_clip_model.safetensors'


class ModelCacheError(RuntimeError):
    pass


@contextmanager
def offline_model(repo: str, filename: str = '') -> Iterator[None]:
    try:
        yield
    except ImportError as exc:
        raise ModelCacheError('Install ML dependencies with python -m pip install -e ".[ml]"') from exc
    except OSError as exc:
        command = f'hf download {repo} {filename}'.rstrip()
        raise ModelCacheError(f'Cannot load {repo} offline. Run `{command}` and retry.') from exc


def cached_weights(repo: str) -> str:
    with offline_model(repo, WEIGHTS):
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id=repo, filename=WEIGHTS, local_files_only=True)
