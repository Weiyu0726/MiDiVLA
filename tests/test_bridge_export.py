import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from export_bridge import BridgePairDataset, build_output_entry, collect_samples


class BridgeExportTests(unittest.TestCase):
    def test_numbered_frames_and_full_archive_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("L", (8, 6), 0).save(root / "frame_009.png")
            Image.new("RGB", (8, 6), "white").save(root / "frame_010.png")
            row = {"instruction": "Move the cup.", "vision": [[1, 2]]}
            manifest = root / "frames.jsonl"
            manifest.write_text("".join(
                json.dumps(dict(row, file_path=name)) + "\n"
                for name in ("frame_009.png", "frame_010.png")
            ))
            samples, stats = collect_samples(manifest, root, offset=1)
            self.assertEqual(stats["valid_records"], 1)
            self.assertEqual(stats["missing_future"], 1)
            clip, index = BridgePairDataset(samples, (4, 6))[0]
            self.assertEqual(index, 0)
            self.assertEqual(tuple(clip.shape), (3, 2, 4, 6))
            self.assertTrue((clip[:, 0] == 0).all() and (clip[:, 1] == 1).all())

            record = build_output_entry(samples[0], list(range(50)), (3, 4, 5))
            self.assertEqual(record["vision"], ["1", "2"])
            self.assertEqual(record["delta"], [str(i) for i in range(50)])
            self.assertEqual(record["delta1"], record["delta"][:9])
            self.assertEqual(record["delta2"], record["delta"][9:25])
            self.assertEqual(record["delta3"], record["delta"][25:])
            self.assertEqual(record["fields"], "[instruction],[vision],delta,delta1,delta2,delta3")
            with self.assertRaises(ValueError):
                build_output_entry(samples[0], [1, 2], (3, 4, 5))
