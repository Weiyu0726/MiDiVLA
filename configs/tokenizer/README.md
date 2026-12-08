# Tokenizer training

Run from the repository root. Set `FRAMES` to a directory of extracted RGB frame sequences. For BridgeData V2, retain the original `bridge-train.tfrecord-…/episode_…/frame….jpg` layout. EgoDex accepts `task/episode/frame….jpg` and Something-Something V2 accepts `clip/frame….jpg`.

```bash
python train_tokenizer.py \
  --dataset-name bridge_v2 --dataset-root "$FRAMES" \
  --output-dir runs/bridge-s1 --constraint-scale S1 --recipe checkout
```

Use `--dry-run` to inspect the resolved architecture, frame sampling, loss weights and schedule. The run writes `run-config.json` beside its checkpoints. The newly saved model files embed the architecture and the scale and noise ratio used for degeneration training. The checkpoint step in the filename follows the original zero-based trainer counter. Use `accelerate launch train_tokenizer.py` with the same flags for multi-process training.

| Parameter | `checkout` | `manuscript` |
| --- | --- | --- |
| Degeneration noise ratio | 0.95 | 0.90 |
| Temporal composition warm-up | Steps 2,000–12,000 | Steps 20,000–30,000 |
| Final temporal composition weight | 0.02 | 0.05 |
| Bridge B → C sampling gap | 8–12 frames | 8–15 frames |

The checkout recipe preserves the local training defaults. The manuscript preset transcribes the listed differences from the paper. Mapping either preset to a final benchmark checkpoint requires the corresponding training log. Both use the current trainer's optimizer implementation (Adam with zero weight decay), learning rate 4e-5, gradient clipping at 0.5, VQ loss weight 0.1 and degeneration loss weight 0.05. The batch size defaults to 64 per process.

The training constraint can be placed at S1, S2 or S3 with `--constraint-scale`. The temporal composition branch always composes S1 embeddings. For a reconstruction-plus-VQ baseline, set both `--degeneration-weight 0` and `--composition-weight 0`. See `--help` for individual noise, loss and frame-gap overrides.

## Training on multiple frame sources

Supply the native roots for each selected group. For example, this configuration mixes EgoDex with only the Bridge training shards.

```bash
python train_tokenizer.py --dataset-name mixed \
  --egodex-root "$EGODEX_FRAMES" --bridge-root "$BRIDGE_FRAMES" --bridge-split train \
  --output-dir runs/egodex-bridge --recipe checkout
```

For Something-Something V2 + Bridge, replace `--egodex-root` with `--ssv2-root`. Provide all three root flags to mix all three sources. The launcher creates a symlink index beneath `mixed-frames/` in the run directory. For later runs, `--dataset-root` can point directly to that prepared index. A grouped tree has two or three top-level folders named `bridge/`, `egodex/` and `sthv2/`, each containing sequence directories.

The original source-specific sampling gaps and the 15% EgoDex cap are used by default. A shared `--offset` or `--third-gap MIN MAX` overrides that gap for all groups. A group flag such as `--bridge-third-gap 8 15` or `--ssv2-offset 30` takes precedence. To set the mixture yourself, pass a relative weight for every selected source, e.g. `--mix-weights bridge=3 sthv2=2`. These weights replace the cap and are rounded to a whole number of samples per batch. The trainer prints the effective batch counts.

Storage and GPU requirements depend on the batch size, model width and dataset. A local small-model CPU smoke test exercised the optimizer step, reconstruction preview and strict weight reload. Full tokenizer training and downstream benchmark evaluation require their respective datasets.
