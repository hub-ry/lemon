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
    from extract import OUT


def convert(weights):
    result = {}
    for key, value in weights.items():
        if not key.startswith('visual.trunk.'):
            continue
        key = key.removeprefix('visual.trunk.')
        if key == 'pos_embed':
            key, value = 'embeddings.position_embedding.weight', value.squeeze(0)
        elif key.startswith('blocks.'):
            key = key.replace('blocks.', 'encoder.layers.').replace('.norm', '.layer_norm')
            if '.attn.qkv.' in key:
                for name, block in zip('qkv', value.chunk(3)):
                    result[key.replace('attn.qkv', f'self_attn.{name}_proj')] = block
                continue
            key = key.replace('attn.proj', 'self_attn.out_proj')
        elif key.startswith('attn_pool.'):
            suffix = key.split('.')[-1]
            if key.startswith('attn_pool.kv.'):
                continue
            if key.startswith('attn_pool.q.'):
                value = torch.cat([value, weights['visual.trunk.attn_pool.kv.'+suffix]])
                key = 'head.attention.in_proj_'+suffix
            else:
                key = key.replace('attn_pool.', 'head.').replace('latent','probe')
                key = key.replace('head.norm.', 'head.layernorm.').replace('head.proj.', 'head.attention.out_proj.')
        else:
            key = key.replace('patch_embed.proj', 'embeddings.patch_embedding').replace('norm.', 'post_layernorm.')
        result[key] = value
    return result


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
