"""Reproducible numerical evidence for the report; no training or downloads."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
import PIL
from clip import CLIP
from image_encoder import ImageEncoder, MultiHeadAttention, TransformerBlock
from text_encoder import TextEncoder

ROOT = Path(__file__).resolve().parent


def structural_checks():
    results = []
    # Explicit image slices independently specify patch and channel order.
    images = np.arange(2 * 3 * 224 * 224, dtype='float32').reshape(2, 3, 224, 224)
    encoder = ImageEncoder.__new__(ImageEncoder)
    patches = encoder.patchify(images)
    for batch in range(2):
        for row in range(7):
            for col in range(7):
                np.testing.assert_array_equal(patches[batch, row * 7 + col],
                    images[batch, :, row*32:(row+1)*32, col*32:(col+1)*32].reshape(-1))
    results.append({'name': 'patch_order', 'passed': True, 'patches_checked': 98})

    # Tiny attention compared against scalar, per-head, per-query softmax.
    rng = np.random.default_rng(20261022)
    width, heads = 8, 2
    weights = {
        'a.in_proj_weight': rng.normal(0, .2, (3*width, width)),
        'a.in_proj_bias': rng.normal(0, .2, 3*width),
        'a.out_proj.weight': rng.normal(0, .2, (width, width)),
        'a.out_proj.bias': rng.normal(0, .2, width),
    }
    attention = MultiHeadAttention(weights, 'a', heads)
    x = rng.normal(size=(2, 4, width))
    qkv = x @ weights['a.in_proj_weight'].T + weights['a.in_proj_bias']
    q, k, v = qkv[..., :width], qkv[..., width:2*width], qkv[..., 2*width:]
    max_error = 0.0
    for causal in (False, True):
        expected = np.zeros_like(x)
        for batch in range(2):
            for head in range(heads):
                sl = slice(head*4, (head+1)*4)
                for query in range(4):
                    keys = range(query+1) if causal else range(4)
                    scores = [sum(float(q[batch, query, d] * k[batch, key, d])
                                  for d in range(head*4, (head+1)*4))/2 for key in keys]
                    exponentials = [math.exp(s-max(scores)) for s in scores]
                    probabilities = [e/sum(exponentials) for e in exponentials]
                    for key, probability in zip(keys, probabilities):
                        expected[batch, query, sl] += probability * v[batch, key, sl]
        expected = expected @ weights['a.out_proj.weight'].T + weights['a.out_proj.bias']
        actual = attention(x, causal=causal)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        max_error = max(max_error, float(np.max(np.abs(actual-expected))))
    results.append({'name': 'attention_scalar_reference', 'passed': True,
                    'max_absolute_error': max_error, 'causal_and_noncausal': True})
    changed = x.copy()
    changed[:, 2:, :] += 20
    np.testing.assert_allclose(attention(x, causal=True)[:, :2],
                               attention(changed, causal=True)[:, :2], atol=1e-12)
    results.append({'name': 'causal_future_invariance', 'passed': True})

    # Zero branch outputs must leave both residual paths equal to the input.
    block = TransformerBlock.__new__(TransformerBlock)
    block.norm1 = lambda value: value
    block.norm2 = lambda value: value
    block.attention = lambda value, causal=False: np.zeros_like(value)
    block.fc1_weight = np.zeros((16, 8))
    block.fc1_bias = np.zeros(16)
    block.fc2_weight = np.zeros((8, 16))
    block.fc2_bias = np.zeros(8)
    block.gelu = lambda value: value
    np.testing.assert_array_equal(block(x), x)
    results.append({'name': 'both_residual_paths', 'passed': True})

    # Repeated EOT tokens: first occurrence, not last occurrence, must be pooled.
    text = TextEncoder.__new__(TextEncoder)
    embedded = np.arange(2*77*4, dtype='float32').reshape(2, 77, 4) + 1
    text.embed = lambda tokens: embedded
    text.blocks = []
    text.post_norm = lambda value: value
    text.projection = np.eye(4, dtype='float32')
    tokens = np.zeros((2, 77), dtype='int64')
    tokens[0, [2, 6]] = 49407
    tokens[1, [3, 8]] = 49407
    pooled = np.stack([embedded[0, 2], embedded[1, 3]])
    expected = pooled / np.sqrt((pooled*pooled).sum(axis=-1, keepdims=True))
    np.testing.assert_allclose(text(tokens), expected)
    results.append({'name': 'first_eot_pooling', 'passed': True})

    loss_model = CLIP.__new__(CLIP)
    loss_model.weights = {'logit_scale': np.array(math.log(2.0))}
    unit = np.eye(3)
    loss = loss_model.contrastive_loss(unit, unit)
    expected_loss = math.log(math.exp(2) + 2) - 2
    np.testing.assert_allclose(loss, expected_loss, atol=1e-12)
    np.testing.assert_allclose(loss_model.contrastive_loss(unit[:1], unit[:1]), 0, atol=1e-12)
    repeated = np.tile(unit[0], (3, 1))
    np.testing.assert_allclose(loss_model.contrastive_loss(repeated, repeated), math.log(3), atol=1e-12)
    assert loss_model.contrastive_loss(unit, unit[[1, 2, 0]]) > loss
    loss_model.weights['logit_scale'] = np.array(math.log(1000.0))
    assert math.isfinite(loss_model.contrastive_loss(unit, unit[[1, 2, 0]]))
    results.append({'name': 'loss_closed_form_and_stability', 'passed': True,
                    'identity_loss': loss, 'expected_identity_loss': expected_loss})
    return results


def main():
    started = time.perf_counter()
    checks = structural_checks()
    model = CLIP()
    gallery = json.loads((ROOT/'demo_data/cases.json').read_text(encoding='utf-8'))['gallery']
    texts = [row['text'] for row in gallery]
    tokens = model.preprocess_text(texts)
    image_features = np.concatenate([model.encode_image(ROOT/'demo_data'/row['image']) for row in gallery])
    text_features = model.encode_text(texts)
    reference_stats = {}
    with np.load(ROOT/'demo_data/reference.npz', allow_pickle=False) as ref:
        np.testing.assert_array_equal(tokens, ref['tokens'])
        for name, actual in [('image_embeddings', image_features), ('text_embeddings', text_features)]:
            expected = ref[name]
            np.testing.assert_allclose(actual, expected, rtol=5e-4, atol=5e-5)
            difference = np.abs(actual-expected)
            reference_stats[name] = {
                'shape': list(actual.shape), 'max_absolute_error': float(difference.max()),
                'mean_absolute_error': float(difference.mean()),
                'max_unit_norm_error': float(np.abs(np.sqrt((actual*actual).sum(axis=-1))-1).max()),
            }
    # Changing tokens after EOT must not change EOT features under causal attention.
    short = model.preprocess_text(['a panda relaxing'])
    altered = short.copy()
    eot = next(index for index, value in enumerate(short[0]) if value == 49407)
    altered[0, eot+1:] = 1234
    both = model.text_encoder(np.concatenate([short, altered]))
    pad_error = float(np.abs(both[0]-both[1]).max())
    np.testing.assert_allclose(both[0], both[1], rtol=5e-4, atol=5e-5)
    checks.append({'name': 'real_text_after_eot_invariance', 'passed': True, 'max_absolute_error': pad_error})
    # Batch processing must preserve individual image features.
    batch_images = np.concatenate([model.preprocess_image(ROOT/'demo_data'/row['image']) for row in gallery[:2]])
    batched_features = model.image_encoder(batch_images)
    batch_error = float(np.abs(batched_features-image_features[:2]).max())
    np.testing.assert_allclose(batched_features, image_features[:2], rtol=5e-4, atol=5e-5)
    checks.append({'name': 'real_image_batch_consistency', 'passed': True, 'max_absolute_error': batch_error})
    result = {
        'environment': {'python': sys.version.split()[0], 'numpy': np.__version__,
                         'pillow': PIL.__version__, 'platform': platform.platform(),
                         'processor': platform.processor(), 'openblas_num_threads': os.environ['OPENBLAS_NUM_THREADS']},
        'tokens_exact_match': True, 'rtol': 5e-4, 'atol': 5e-5,
        'reference': reference_stats, 'checks': checks,
        'symmetric_clip_loss': model.contrastive_loss(image_features, text_features),
        'model_metadata': model.metadata,
        'elapsed_seconds': time.perf_counter()-started,
    }
    output = ROOT/'evaluation/numerical_validation.json'
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print('Saved:', output)


if __name__ == '__main__':
    main()
