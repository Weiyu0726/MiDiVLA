import unittest

import torch
from laq_model.multi_scale_vq import MultiScaleVectorQuantizer


class ScaleNoiseTests(unittest.TestCase):
    def setUp(self):
        from experiments.findings import scale_noise_sweep as sweep
        self.sweep = sweep
        torch.manual_seed(17)
        self.vq = MultiScaleVectorQuantizer(vocab_size=16, embedding_dim=4, dim=8,
                    v_patch_nums=(3, 4, 5), code_seq_len=5, device='cpu').eval()
        self.features = torch.randn(1, 4, 5, 5)
        self.cache = sweep.cache_scales(self.vq, self.features)

    def test_clean_quantization_matches_existing_methods(self):
        residual = self.features.clone()
        for k, item in enumerate(self.cache):
            indices, contribution, _ = self.vq._quantize_scale(residual, batch_size=1,
                height=5, width=5, patch_num=self.vq.v_patch_nums[k], scale_index=k, num_scales=3)
            torch.testing.assert_close(item['indices'], indices, rtol=0, atol=0)
            torch.testing.assert_close(item['contribution'], contribution, rtol=0, atol=0)
            actual = self.sweep.quantize_flat(self.vq, item['input'], k, self.features.shape)
            torch.testing.assert_close(actual[1], contribution, rtol=0, atol=0)
            residual = residual - contribution

    def test_zero_ratio_and_unselected_scales_are_exact(self):
        for selected in range(3):
            noise = torch.randn_like(self.cache[selected]['input'])
            clean = self.sweep.corrupt_scale(self.vq, self.cache, self.features.shape, selected, 0, noise)
            changed = self.sweep.corrupt_scale(self.vq, self.cache, self.features.shape, selected, .95, noise)
            for k, item in enumerate(self.cache):
                torch.testing.assert_close(clean[k]['contribution'], item['contribution'], rtol=0, atol=0)
                if k != selected:
                    torch.testing.assert_close(changed[k]['indices'], item['indices'], rtol=0, atol=0)
                    torch.testing.assert_close(changed[k]['contribution'], item['contribution'], rtol=0, atol=0)

    def test_full_noise_uses_noise_only_and_does_not_mutate_cache(self):
        selected = 1
        original = self.cache[selected]['input'].clone()
        noise = torch.randn_like(original)
        result = self.sweep.corrupt_scale(self.vq, self.cache, self.features.shape, selected, 1, noise)
        expected = self.sweep.quantize_flat(self.vq, noise, selected, self.features.shape)
        torch.testing.assert_close(result[selected]['indices'], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(self.cache[selected]['input'], original, rtol=0, atol=0)
        repeat = self.sweep.corrupt_scale(self.vq, self.cache, self.features.shape, selected, 1, noise)
        torch.testing.assert_close(result[selected]['contribution'], repeat[selected]['contribution'], rtol=0, atol=0)

    def test_invalid_ratio_is_rejected(self):
        for ratio in (-.05, 1.05):
            with self.assertRaises(ValueError):
                self.sweep.corrupt_scale(self.vq, self.cache, self.features.shape, 0, ratio, self.cache[0]['input'])

    def test_ssim_identity_and_contrast(self):
        x = torch.rand(1, 3, 24, 24)
        self.assertAlmostEqual(self.sweep.ssim(x, x), 1, places=5)
        self.assertLess(self.sweep.ssim(torch.zeros_like(x), torch.ones_like(x)), .001)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
