"""Compare image retrieval with a frozen text-only listing encoder."""
import json

import numpy as np
import torch
from extract import OUT
from transformers import AutoModel, AutoTokenizer

from lemon_app.model_cache import offline_model

if __name__ == '__main__':
    torch.set_num_threads(3)
    name = 'sentence-transformers/all-MiniLM-L6-v2'
    with offline_model(name):
        tokenize = AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = AutoModel.from_pretrained(name, local_files_only=True).eval()
    rows = json.loads(str(np.load(OUT/'photos.npz')['rows']))
    features = []
    with torch.inference_mode():
        for i in range(0,len(rows),64):
            inputs = tokenize([r['brand']+' '+r['title'] for r in rows[i:i+64]],
                              truncation=True, max_length=128, padding=True, return_tensors='pt')
            mask = inputs.attention_mask.unsqueeze(-1)
            features.append(((model(**inputs).last_hidden_state*mask).sum(1)/mask.sum(1)).numpy())
    np.savez_compressed(OUT/'text.npz', x=np.vstack(features), ids=[r['digest'] for r in rows])
