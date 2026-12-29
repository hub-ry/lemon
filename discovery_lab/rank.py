"""Rank new listing photos with optional cross-catalog creator collections."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from evaluate import load
from policy import collaborative, fit
from siglip import embeddings


def files(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in {'.jpg','.png','.webp','.jpeg'} and not p.name.startswith('.'))


def rank(x, y, items, references, groups):
    scores = fit(x, y).decision_function(items)
    bonus = collaborative(np.vstack([x,items]), y, groups, references)
    return scores, bonus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--creators',type=Path)
    args = parser.parse_args()
    rows, vectors = load()
    candidates = files(args.folder)
    if not candidates:
        parser.error('No candidate photos')
    refs, groups = [], []
    if args.creators:
        for folder in sorted(args.creators.iterdir()):
            if folder.is_dir():
                images = files(folder)
                if len(images)>1:
                    groups.append(list(range(len(refs),len(refs)+len(images))))
                    refs.extend(images)
        if not groups:
            parser.error('Provide one subfolder per creator with at least two images')
    features = normalize(embeddings([{'path':p} for p in candidates+refs]))
    items, references = features[:len(candidates)], features[len(candidates):]
    scores, bonus = rank(vectors['siglip'],np.array([int(r['label']==1) for r in rows]),items,references,groups)
    writer = csv.writer(sys.stdout)
    writer.writerow(['photo','taste_score','creator_signal','combined_score'])
    for i in np.argsort(-(scores+2*bonus)):
        writer.writerow([candidates[i],scores[i],bonus[i],scores[i]+2*bonus[i]])


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
