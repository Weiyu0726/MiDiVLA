"""Convert LAPA-style trajectory annotations to seven discretized robot actions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def prepare(records, bins):
    if bins < 1 or not records:
        raise ValueError("Provide at least one annotation and a positive bin count")
    actions = np.asarray(
        [record["conversations"][1]["raw_actions"] for record in records], dtype=float
    )
    if actions.shape != (len(records), 7) or not np.isfinite(actions).all():
        raise ValueError("Each annotation must contain seven finite action values")
    if not np.isin(actions[:, 6], [0, 1]).all():
        raise ValueError("Expected a binary gripper value in the seventh position")

    quantiles = np.linspace(0, 1, bins + 1)
    edges = []
    for axis in actions[:, :6].T:
        axis_edges = np.unique(np.quantile(axis, quantiles))
        # A constant axis still needs an interval for midpoint decoding.
        if len(axis_edges) == 1:
            axis_edges = np.repeat(axis_edges, 2)
        edges.append(axis_edges.tolist())
    edges.append([-0.5, 0.5, 1.5])

    rows = []
    for record, action in zip(records, actions):
        tokens = [
            int(np.searchsorted(bounds[1:-1], value, side="right"))
            for bounds, value in zip(edges[:6], action[:6])
        ]
        prompt = record["conversations"][0]["value"].replace("<image>\n", "")
        row = {key: value for key, value in record.items() if key != "conversations"}
        row.update(
            raw_actions=action.tolist(),
            action=[*tokens, int(action[6])],
            instruction=f"<s> You are a helpful assistant. USER: {prompt} ASSISTANT:",
            fields="[instruction],[vision],action",
        )
        rows.append(row)
    return rows, edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "--input_path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bins", "--discretize_bins", type=int, default=256)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as stream:
        rows, edges = prepare(json.load(stream), args.bins)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "actions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    # The LAPA robot decoder expects one header and one row per action dimension.
    with (args.output_dir / "action_bins.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        width = max(map(len, edges))
        writer.writerow(range(width))
        for axis_edges in edges:
            writer.writerow(axis_edges + [""] * (width - len(axis_edges)))
    print(f"Wrote {len(rows)} annotations and seven bin tables to {args.output_dir}")


if __name__ == "__main__":
    main()
