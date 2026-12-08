# VLA training

Point each run at the same exported JSONL archive and choose the action-token target when starting training. `S1` is the paper setting. `S2`, `S3`, `S1+S3`, and `all` are useful for ablations. Combinations always follow coarse-to-fine order.

| Target | IDs per transition | Archive source |
| --- | ---: | --- |
| S1 | 9 | `delta1` |
| S2 | 16 | `delta2` |
| S3 | 25 | `delta3` |
| S1+S3 | 34 | `delta1` followed by `delta3` |
| all | 50 | S1, S2, S3 in order, matching `delta` |

Each row also supplies an `instruction` and 256 precomputed `vision` IDs for one image. The data loader selects the requested IDs in memory. Every image token, instruction token, delimiter, and padding position receives zero weight in the selected-scale pretraining objective. Overlong examples that would lose a selected target in the default padded mode raise an error. Increase `SEQ_LENGTH` for that dataset.

## Environment

Use a separate Python 3.10 environment for the JAX policy. Run the commands below from the repository root.

```bash
python -m pip install -r policy/requirements.txt
```

For NVIDIA training, also install `jax[cuda12]==0.6.2` in the policy environment. Supply the LWM SentencePiece model and pretrained streaming parameters. The tokenizer quick start at the repository root uses a separate PyTorch checkpoint.

## Inspect the actual training batch

```bash
python policy/inspect_batch.py --dataset "$DATASET" --tokenizer "$TOKENIZER" --target-scale S1
python policy/inspect_batch.py --dataset "$DATASET" --tokenizer "$TOKENIZER" --target-scale S1+S3
```

The output lists the selected target IDs and their positions in the next-token prediction batch. Each command samples one record. Use a one-record JSONL to compare the same transition across runs.

## Pretrain

```bash
export DATASET=/path/to/all-scales.jsonl
export TOKENIZER=/path/to/tokenizer.model
export CHECKPOINT=/path/to/lwm-streaming-params
export OUTPUT_DIR=/path/to/runs
bash policy/pretrain.sh S1
```

The launcher passes `--target_scale=S1` to `latent_pretraining.train`. Replace the final argument to choose another target. `BATCH_SIZE`, `SEQ_LENGTH`, `STEPS`, and `MESH_DIM` can be overridden for the hardware and dataset. Additional JAX trainer flags can follow the scale. The example uses a 128-class latent head, bf16, batch size 256, sequence length 400 and 18,000 steps. A milestone including model parameters is written at the final step. The historical checkout’s mixed text/delta objective remains available to existing direct callers that omit `--target_scale` and configure their own record fields.

## Adapt on robot actions

Use robot JSONL records with seven discretized `action` IDs, seven continuous `raw_actions`, and an instruction. For records with cached vision codes, include `vision` and set `fields` to `[instruction],[vision],action`. For raw images, include an `image` path and point `IMAGE_ROOT` and `VQGAN` at the image directory and frozen visual tokenizer.

```bash
export DATASET=/path/to/robot.jsonl
export CHECKPOINT=/path/to/pretrained-vla-streaming-params
bash policy/finetune.sh
```

For robot records that also contain exported latent IDs, `bash policy/finetune.sh --target_scale=S1` conditions the seven action predictions on the nine selected latent IDs. The adapted checkout computes latent/action metrics and optimizes the executable-action loss. The paper also describes auxiliary latent-action supervision during adaptation. The historical configuration and auxiliary weight for the reported policy remain to be verified. The launcher uses batch size 128, sequence length 400 and 1,500 steps and saves a final milestone.

## Source and checks

The JAX model, training loop and JSONL loader derive from the LAPA checkout at commit `46aca51d7faebcec02d7d323bbb3820c2df07bc6`. MiDiVLA adds training-time scale selection and the matching pretraining loss mask. The included license covers the LAPA code. [LAPA](https://github.com/LatentActionPretraining/LAPA) · [License](LICENSE-LAPA)

```bash
cd policy
python -m unittest discover -s tests -v
```
