"""Encode locally cached listing photos without fetching or changing listings."""
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from lemon_app.config import IMAGE_DIR, OUT  # noqa: E402
from lemon_app.model_cache import offline_model


def photos(folder):
    paths = {p.stem: p for p in folder.glob('*.jpg')}
    seen = set()
    with sqlite3.connect(f'file:{ROOT}/personal_finder.sqlite?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute('SELECT listing_key,title,brand,price,image_url,label,voted_at FROM personal_votes ORDER BY voted_at,listing_key'):
            key = hashlib.sha256(row['image_url'].encode()).hexdigest()[:24]
            if key not in paths:
                continue
            digest = hashlib.sha256(paths[key].read_bytes()).hexdigest()
            if digest not in seen:
                seen.add(digest)
                yield dict(row, path=str(paths[key]), digest=digest)


def main(folder):
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    torch.set_num_threads(5)
    name = 'openai/clip-vit-base-patch32'
    with offline_model(name):
        processor = CLIPImageProcessor.from_pretrained(name, local_files_only=True)
        model = CLIPVisionModelWithProjection.from_pretrained(name, local_files_only=True).eval()
    OUT.mkdir(exist_ok=True, parents=True)
    rows = list(photos(folder))
    if not rows:
        raise SystemExit('No matching photos')
    features = []
    with torch.inference_mode():
        for i in range(0, len(rows), 24):
            images = [ImageOps.exif_transpose(Image.open(r['path'])).convert('RGB') for r in rows[i:i+24]]
            batch = processor(images=images, return_tensors='pt')
            result = model(**batch)
            features.append(result.image_embeds.numpy())
            if i % 120 == 0:
                print(i, len(rows), flush=True)
    np.savez_compressed(OUT/'photos.npz', rows=json.dumps(rows), clip=np.vstack(features))


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else IMAGE_DIR)
