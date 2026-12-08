import unittest

from tools.prepare_robot_actions import prepare


class RobotActionTests(unittest.TestCase):
    def test_quantile_bins_round_trip_for_constant_axes(self):
        records = [
            {"image": f"{i}.png", "conversations": [
                {"value": "<image>\nMove the cup."},
                {"raw_actions": [i, 0, 0, 0, 0, 0, i % 2]},
            ]}
            for i in range(3)
        ]
        rows, edges = prepare(records, bins=2)
        self.assertEqual([row["action"][0] for row in rows], [0, 1, 1])
        self.assertEqual([row["action"][-1] for row in rows], [0, 1, 0])
        self.assertEqual(rows[0]["fields"], "[instruction],[vision],action")
        for row in rows:
            for axis, code in enumerate(row["action"]):
                self.assertLess(code + 1, len(edges[axis]))
                self.assertLessEqual(edges[axis][code], row["raw_actions"][axis])
                self.assertGreaterEqual(edges[axis][code + 1], row["raw_actions"][axis])
        self.assertIn("conversations", records[0])
