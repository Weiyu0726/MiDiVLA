import json
import tempfile
import unittest
from pathlib import Path

from latent_pretraining.data import DatasetFactory
from latent_pretraining.scale_targets import configure_scale_dataset, select_ids


class TinyTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    vocab_size = 1000

    def encode(self, text):
        return [20] * len(text.split())


class ScaleSelectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        ids = [str(i) for i in range(50)]
        self.record = dict(instruction="Move the cup", vision=[1000] * 256,
                           fields="[instruction],[vision],delta,delta1,delta2,delta3",
                           delta=ids, delta1=ids[:9], delta2=ids[9:25], delta3=ids[25:])
        self.path = Path(self.temp.name, "all.jsonl")
        self.path.write_text(json.dumps(self.record) + "\n")

    def batch(self, scale, length=400):
        config = DatasetFactory.get_default_config()
        config.type = "json_vision_delta"
        config.json_delta_dataset.update(dict(path=str(self.path), batch_size=1,
                                               seq_length=length, use_data_sharded_loader=False))
        dataset = DatasetFactory.load_dataset(configure_scale_dataset(config, scale),
                                              TinyTokenizer(), node_info={})
        batch, _ = next(iter(dataset))
        return batch

    def test_choice_changes_only_the_training_view(self):
        original = self.path.read_bytes()
        for scale, expected in (("S1", range(9)), ("s2", range(9, 25)),
                                ("S3", range(25, 50)), ("S3+S1", [*range(9), *range(25, 50)]),
                                ("all", range(50))):
            with self.subTest(scale=scale):
                batch = self.batch(scale)
                loss_mask = batch["loss_masks"][0].astype(bool)
                delta_mask = batch["target_delta_masks"][0]
                self.assertEqual(loss_mask.tolist(), delta_mask.tolist())
                self.assertEqual(batch["target_tokens"][0, loss_mask].tolist(), list(expected))
                self.assertEqual(batch["input_tokens"][0, batch["input_delta_masks"][0]].tolist(),
                                 list(expected))
        self.assertEqual(original, self.path.read_bytes())

    def test_read_old_archive_with_concatenated_delta(self):
        self.assertEqual(select_ids({"delta": self.record["delta"]}, "s2"), list(range(9, 25)))

    def test_invalid_or_ambiguous_choice(self):
        for choice in ("S4", "S1+S1", "all+S3", ""):
            with self.subTest(choice=choice), self.assertRaises(ValueError):
                select_ids(self.record, choice)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            select_ids({**self.record, "delta1": [42] * 9}, "S1")

    def test_bad_target_fails_before_training(self):
        for bad in (True, -1, 128, 2.3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                select_ids({"delta1": [bad] * 9}, "S1")
        with self.assertRaises(ValueError):
            select_ids({"delta1": [1]}, "S1")
        with self.assertRaisesRegex(ValueError, "truncate"):
            self.batch("all", length=275)


if __name__ == "__main__":
    unittest.main()
