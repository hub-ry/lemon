"""Shared timm to Transformers weight conversion."""
MODA_REPO = 'HopitAI/moda-fashion-distilled'


def convert(weights):
    import torch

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
                for name, block in zip('qkv', value.chunk(3), strict=True):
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
