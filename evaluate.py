"""Evaluate every local demo pair in both directions, with text ablations.

Run: python evaluate.py
No teacher features are used. The curated gallery is not a held-out test set.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
from clip import CLIP


ROOT = Path(__file__).resolve().parent


def summarize(ranks):
    """Ranks are one-based; exactly one source-paired positive per query."""
    return {
        'queries': len(ranks),
        'recall_at_1': sum(rank <= 1 for rank in ranks) / len(ranks),
        'recall_at_5': sum(rank <= 5 for rank in ranks) / len(ranks),
        'recall_at_10': sum(rank <= 10 for rank in ranks) / len(ranks),
        'mrr': sum(1.0 / rank for rank in ranks) / len(ranks),
        'mean_rank': statistics.mean(ranks),
        'median_rank': statistics.median(ranks),
    }


def evaluate_direction(scores, gallery, direction):
    """Rows are queries; columns are candidates in the same paired order."""
    details = []
    for query, row in enumerate(scores):
        order = sorted(range(len(row)), key=lambda candidate: -float(row[candidate]))
        rank = order.index(query) + 1
        best_negative = next(candidate for candidate in order if candidate != query)
        details.append({
            'query_index': query,
            'article_id': gallery[query]['article_id'],
            'headline': gallery[query]['headline'],
            'positive_rank': rank,
            'positive_score': float(row[query]),
            'positive_minus_best_negative': float(row[query] - row[best_negative]),
            'top3': [
                {'article_id': gallery[candidate]['article_id'],
                 'headline': gallery[candidate]['headline'],
                 'score': float(row[candidate]),
                 'is_positive': candidate == query}
                for candidate in order[:3]
            ],
        })
    result = {'direction': direction, 'metrics': summarize([d['positive_rank'] for d in details]),
              'details': details}
    result['metrics']['mean_positive_minus_best_negative'] = statistics.mean(
        detail['positive_minus_best_negative'] for detail in details)
    return result


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'evaluation/results.json')
    args = parser.parse_args()
    cases_path = ROOT / 'demo_data/cases.json'
    demo = json.loads(cases_path.read_text(encoding='utf-8'))
    gallery = demo['gallery']
    if len(gallery) < 2 or len({row['article_id'] for row in gallery}) != len(gallery):
        raise ValueError('Evaluation requires at least two uniquely paired source IDs.')
    start = time.perf_counter()
    model = CLIP()
    loaded = time.perf_counter()
    images = np.concatenate([
        model.encode_image(ROOT / 'demo_data' / row['image']) for row in gallery
    ])
    images_done = time.perf_counter()
    variants = {
        'caption_and_headline': [row['text'] for row in gallery],
        'caption_only': [row['caption'] for row in gallery],
        'headline_only': [row['headline'] for row in gallery],
    }
    experiments = []
    for name, queries in variants.items():
        before = time.perf_counter()
        texts = model.encode_text(queries)
        scores = model.similarity(images, texts)
        experiment = {
            'text_variant': name,
            'texts': queries,
            'text_encoding_and_scoring_seconds': time.perf_counter() - before,
            'image_by_text_cosine_matrix': scores.tolist(),
            'image_to_text': evaluate_direction(scores, gallery, 'image_to_text'),
            'text_to_image': evaluate_direction(scores.T, gallery, 'text_to_image'),
        }
        experiments.append(experiment)
        for direction in ('text_to_image', 'image_to_text'):
            metrics = experiment[direction]['metrics']
            print(f'{name:22} {direction:14} '
                  f'R@1={metrics["recall_at_1"]:.0%} R@5={metrics["recall_at_5"]:.0%} '
                  f'R@10={metrics["recall_at_10"]:.0%} MRR={metrics["mrr"]:.4f} '
                  f'MeanR={metrics["mean_rank"]:.2f} MedR={metrics["median_rank"]:.2f}', flush=True)
    finished = time.perf_counter()
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                              capture_output=True, text=True)
    result = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'code_revision_before_evaluation_commit': revision.stdout.strip() if revision.returncode == 0 else None,
        'source_sha256': {name: digest(ROOT / name) for name in
                          ('evaluate.py', 'image_encoder.py', 'text_encoder.py', 'clip.py',
                           'preprocess_image.py', 'preprocess_text.py', 'openclip.npz',
                           'demo_data/cases.json')},
        'protocol': {
            'gallery_size': len(gallery),
            'queries_per_direction_per_variant': len(gallery),
            'positive_definition': 'The image and text with the same source article_id.',
            'tie_break': 'Descending cosine score; original gallery order for exact ties.',
            'selection': demo.get('selection', demo.get('description')),
            'limitations': [
                'Ten curated fine-tuned-model successes; not an independent or random test set.',
                'Training overlap is unknown; no held-out generalization claim is supported.',
                'R@10 is always 100% with ten candidates and one guaranteed positive.',
                'Text ablations reuse the same curated pairs, rather than adding new samples.',
                'Only exact source pairs are positives; other semantically valid matches are not annotated.',
                'Full 20000-image gallery assets and teacher gallery features are absent locally.',
            ],
            'random_ranking_expected': {
                'recall_at_1': 1 / len(gallery),
                'recall_at_5': min(5, len(gallery)) / len(gallery),
                'recall_at_10': min(10, len(gallery)) / len(gallery),
                'mrr': sum(1 / rank for rank in range(1, len(gallery) + 1)) / len(gallery),
            },
        },
        'gallery': gallery,
        'timing_seconds': {'load_model': loaded - start,
                           'encode_all_images': images_done - loaded,
                           'inference_and_metrics_total': finished - start},
        'experiments': experiments,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Saved:', args.output)


if __name__ == '__main__':
    main()
