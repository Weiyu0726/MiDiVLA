import unittest

import jax.numpy as jnp
import numpy as np
from tux import cross_entropy_loss_and_accuracy

from latent_pretraining.train import MODELS, evaluation_metrics, token_objective


class PolicyObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.batch = {
            "target_tokens": jnp.array([[0, 1, 1, 0]]),
            "loss_masks": jnp.ones((1, 4)),
            "target_vision_masks": jnp.array([[True, False, False, False]]),
            "target_delta_masks": jnp.array([[False, False, True, False]]),
            "target_action_masks": jnp.array([[False, False, False, True]]),
        }
        self.scores = jnp.array([[[3., 0.], [0., 3.], [0., 2.], [2., 0.]]])

    def test_selection_keeps_legacy_text_weighting_separate(self):
        logits = {name: self.scores for name in ("vision", "text", "delta")}
        combined, legacy = token_objective(logits, self.batch, "")
        chosen, selected = token_objective(logits, self.batch, "S1+S3")
        text_ids = jnp.array([[0, 1, 0, 0]])
        for metrics, weights in [(legacy, [0, 1, 1, 1]), (selected, [0, 1, 0, 1])]:
            expected, _ = cross_entropy_loss_and_accuracy(self.scores, text_ids, jnp.array([weights]))
            np.testing.assert_array_equal(metrics["text_loss"], expected)
        np.testing.assert_array_equal(combined, 0.99 * legacy["delta_loss"] + 0.01 * legacy["text_loss"])
        np.testing.assert_array_equal(chosen, selected["delta_loss"])

    def test_seen_and_unseen_metrics_for_every_modality(self):
        for mode, (_, heads) in MODELS.items():
            with self.subTest(mode=mode):
                logits = {head: self.scores for head in heads}
                loss, metrics = token_objective(logits, self.batch, "", evaluation=True)
                seen = evaluation_metrics(loss, metrics, unseen=False)
                unseen = evaluation_metrics(loss, metrics, unseen=True)
                self.assertTrue(set(seen).isdisjoint(unseen))
                if "action" in heads:
                    np.testing.assert_array_equal(loss, metrics["action_loss"])
                    self.assertEqual(set(unseen), {
                        "unseen_eval_loss", "unseen_eval_action_accuracy",
                        "unseen_eval_action_loss", "unseen_eval_action_l1_loss",
                    })
                else:
                    self.assertEqual(set(unseen), {"unseen_" + name for name in seen})
