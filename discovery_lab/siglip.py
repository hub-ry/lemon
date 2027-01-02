"""Load cached timm SigLIP B/16 weights into Transformers without timm."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file
from transformers import SiglipVisionConfig, SiglipVisionModel

if __package__:
    from .extract import OUT
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from extract import OUT

from lemon_app.vision_weights import convert  # noqa: E402


def embeddings(rows):
    torch.set_num_threads(5)
    path = next(Path.home().glob('.cache/huggingface/hub/models--timm--ViT-B-16-SigLIP/snapshots/*/open_clip_model.safetensors'))
    model = SiglipVisionModel(SiglipVisionConfig()).vision_model.eval()
    model.load_state_dict(convert(load_file(path)))
    outputs = []
    with torch.inference_mode():
        for i in range(0,len(rows),16):
            imgs = [ImageOps.exif_transpose(Image.open(r['path'])).convert('RGB').resize((224,224), Image.Resampling.BICUBIC) for r in rows[i:i+16]]
            x = torch.tensor(np.stack(imgs), dtype=torch.float32).permute(0,3,1,2)/127.5-1
            outputs.append(model(x).pooler_output.numpy())
            if i%128 == 0:
                print(i, flush=True, file=sys.stderr)
    return np.vstack(outputs)


def encode():
    rows = json.loads(str(np.load(OUT/'photos.npz')['rows']))
    np.savez_compressed(OUT/'siglip.npz', x=embeddings(rows), ids=[r['digest'] for r in rows])


if __name__ == '__main__':
    encode()
