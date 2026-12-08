import unittest

import torch

from laq_model import LatentActionQuantizationMultiScale
from laq_model.checkpoint import DEFAULT_MODEL_CONFIG


class PairEncodingTests(unittest.TestCase):
    @torch.inference_mode()
    def test_inference_and_training_agree_on_every_scale(self):
        torch.manual_seed(7)
        config = dict(DEFAULT_MODEL_CONFIG, dim=32, dim_head=16, heads=2,
                      image_size=64, patch_size=8, spatial_depth=1, temporal_depth=1)
        model = LatentActionQuantizationMultiScale(**config).eval()
        pair = torch.rand(2, 3, 2, 64, 64)
        named = model.encode_pair_ids(pair)
        self.assertEqual(list(named), ["S1", "S2", "S3"])
        self.assertEqual([tuple(ids.shape) for ids in named.values()], [(2, 9), (2, 16), (2, 25)])
        expected = torch.cat(list(named.values()), dim=1)
        self.assertTrue(torch.equal(model.inference(pair, return_only_codebook_ids=True), expected))
        self.assertTrue(torch.equal(model(pair, return_only_codebook_ids=True), expected))
