"""Unit and CLI integration tests for NumPy OpenCLIP components.

Uses only Python's standard library unittest plus NumPy (already in requirements.txt).
The CLI export test runs automatically when local openclip.npz is present and skips
cleanly on weightless checkouts.
"""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from clip import CLIP
from image_encoder import ImageEncoder, MultiHeadAttention, TransformerBlock
from text_encoder import TextEncoder

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'openclip.npz'


def _make_stub_clip(logit_scale_value: float) -> CLIP:
    model = CLIP.__new__(CLIP)
    model.weights = {'logit_scale': np.array(logit_scale_value, dtype='float32')}
    return model


class NumPyOpenCLIPUnitTests(unittest.TestCase):
    """Lightweight deterministic unit checks for TODO-01 through TODO-09."""

    def test_patchify_row_major_and_channel_order(self):
        enc = ImageEncoder.__new__(ImageEncoder)
        images = np.arange(2 * 3 * 224 * 224, dtype='float32').reshape(2, 3, 224, 224)
        patches = enc.patchify(images)
        self.assertEqual(patches.shape, (2, 49, 3072))
        for b in range(2):
            for row in range(7):
                for col in range(7):
                    expected = images[b, :, row * 32:(row + 1) * 32, col * 32:(col + 1) * 32].reshape(-1)
                    np.testing.assert_array_equal(patches[b, row * 7 + col], expected)

    def test_split_heads_and_causal_future_invariance(self):
        rng = np.random.default_rng(42)
        d, h = 8, 2
        weights = {
            'p.in_proj_weight': rng.normal(size=(3 * d, d)).astype('float64'),
            'p.in_proj_bias': rng.normal(size=(3 * d,)).astype('float64'),
            'p.out_proj.weight': rng.normal(size=(d, d)).astype('float64'),
            'p.out_proj.bias': rng.normal(size=(d,)).astype('float64'),
        }
        attn = MultiHeadAttention(weights, 'p', h)
        x = rng.normal(size=(2, 5, d))
        self.assertEqual(attn.split_heads(x).shape, (2, h, 5, d // h))

        x_perturbed = x.copy()
        x_perturbed[:, 2:, :] += 50.0
        out_base = attn(x, causal=True)
        out_perturbed = attn(x_perturbed, causal=True)
        np.testing.assert_allclose(out_base[:, :2, :], out_perturbed[:, :2, :], atol=1e-12, rtol=0.0)

    def test_transformer_block_dual_residual_identity(self):
        d, h = 8, 2
        weights = {
            'b.ln_1.weight': np.ones(d, dtype='float32'),
            'b.ln_1.bias': np.zeros(d, dtype='float32'),
            'b.ln_2.weight': np.ones(d, dtype='float32'),
            'b.ln_2.bias': np.zeros(d, dtype='float32'),
            'b.attn.in_proj_weight': np.zeros((3 * d, d), dtype='float32'),
            'b.attn.in_proj_bias': np.zeros(3 * d, dtype='float32'),
            'b.attn.out_proj.weight': np.zeros((d, d), dtype='float32'),
            'b.attn.out_proj.bias': np.zeros(d, dtype='float32'),
            'b.mlp.c_fc.weight': np.zeros((4 * d, d), dtype='float32'),
            'b.mlp.c_fc.bias': np.zeros(4 * d, dtype='float32'),
            'b.mlp.c_proj.weight': np.zeros((d, 4 * d), dtype='float32'),
            'b.mlp.c_proj.bias': np.zeros(d, dtype='float32'),
        }
        block = TransformerBlock(weights, 'b', h)
        x = np.linspace(-2.0, 2.0, 2 * 4 * d, dtype='float32').reshape(2, 4, d)
        np.testing.assert_array_equal(block(x, causal=False), x)
        np.testing.assert_array_equal(block(x, causal=True), x)

    def test_text_encoder_pools_first_eot_when_multiple_eots_exist(self):
        enc = TextEncoder.__new__(TextEncoder)
        enc.embedding = np.zeros((49408, 4), dtype='float32')
        enc.embedding[10] = [1.0, 0.0, 0.0, 0.0]
        enc.embedding[49407] = [0.0, 3.0, 4.0, 0.0]
        enc.position = np.zeros((5, 4), dtype='float32')
        enc.position[1] = [1.0, 0.0, 0.0, 0.0]
        enc.position[3] = [0.0, 0.0, 0.0, 9.0]
        enc.blocks = []
        enc.post_norm = lambda arr: arr
        enc.projection = np.eye(4, dtype='float32')

        # First EOT at pos 1 (row 0) and pos 2 (row 1); trailing EOTs at pos 3/4 must be ignored.
        tokens = np.array([
            [10, 49407, 10, 49407, 0],
            [10, 10, 49407, 49407, 0],
        ], dtype='int64')
        out = enc(tokens)
        expected_0 = np.array([1.0, 3.0, 4.0, 0.0], dtype='float32')
        expected_0 /= np.linalg.norm(expected_0)
        expected_1 = np.array([0.0, 3.0, 4.0, 0.0], dtype='float32')
        expected_1 /= np.linalg.norm(expected_1)
        np.testing.assert_allclose(out[0], expected_0, atol=1e-6)
        np.testing.assert_allclose(out[1], expected_1, atol=1e-6)

    def test_similarity_and_contrastive_loss_edge_cases(self):
        model = _make_stub_clip(math.log(2.0))
        single = np.array([[1.0, 0.0]], dtype='float32')
        self.assertAlmostEqual(model.contrastive_loss(single, single), 0.0, places=12)

        identical = np.tile(np.array([[1.0, 0.0, 0.0]], dtype='float32'), (3, 1))
        self.assertAlmostEqual(model.contrastive_loss(identical, identical), math.log(3.0), places=6)

        eye = np.eye(3, dtype='float32')
        expected = math.log(math.exp(2.0) + 2.0) - 2.0
        self.assertAlmostEqual(model.contrastive_loss(eye, eye), expected, places=6)

        huge_scale = _make_stub_clip(math.log(500.0))
        loss_large = huge_scale.contrastive_loss(eye, eye)
        self.assertTrue(math.isfinite(loss_large) and loss_large >= 0.0)

    def test_rank_descending_and_stable_tie_breaking(self):
        model = _make_stub_clip(0.0)
        scores = np.array([0.2, 0.8, 0.8, 0.5, 0.2], dtype='float32')
        order = model.rank(scores)
        np.testing.assert_array_equal(order, np.array([1, 2, 3, 0, 4], dtype='int64'))


class CLIIntegrationTests(unittest.TestCase):
    """CLI input validation and end-to-end --output export checks."""

    def test_cli_missing_image_fails_fast_without_traceback(self):
        missing = ROOT / 'nonexistent_image_for_cli_check.jpg'
        proc = subprocess.run(
            [sys.executable, 'test.py', '--image', str(missing)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn('Image file not found', proc.stderr)
        self.assertNotIn('Traceback', proc.stderr)

    @unittest.skipUnless(WEIGHTS.is_file(), 'openclip.npz not present in project root')
    def test_cli_text_and_image_output_export(self):
        cases = json.loads((ROOT / 'demo_data/cases.json').read_text(encoding='utf-8'))
        sample_img = ROOT / 'demo_data' / cases['gallery'][-1]['image']
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / 'exported'
            proc = subprocess.run(
                [
                    sys.executable,
                    'test.py',
                    '--text',
                    'a panda relaxing',
                    '--image',
                    str(sample_img),
                    '--output',
                    str(out_dir),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for subdir in ('text', 'image'):
                self.assertTrue((out_dir / subdir / '01.jpg').is_file())
                self.assertTrue((out_dir / subdir / '01.txt').is_file())
                exported = json.loads((out_dir / subdir / 'results.json').read_text(encoding='utf-8'))
                self.assertEqual(len(exported), 1)
                self.assertIn('article_id', exported[0])
                self.assertIn('score', exported[0])
            img_results = json.loads((out_dir / 'image/results.json').read_text(encoding='utf-8'))
            self.assertEqual(img_results[0]['article_id'], cases['gallery'][-1]['article_id'])


if __name__ == '__main__':
    unittest.main()
