<h1 align="center" id="midivla">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/midivla-wordmark.png">
    <source media="(prefers-color-scheme: dark)" srcset="assets/midivla-logo-dark.webp">
    <img src="assets/midivla-logo.webp" width="320" alt="MiDiVLA">
  </picture>
</h1>

<p align="center">
  <strong>Pretraining Vision-Language-Action Models with<br>
  Multi-Scale Decoupled Latent Actions from Internet Videos</strong>
</p>

<p align="center">
  Weiyu Zhao, Haozhe Xie, Shuo Yang, Sizhe Zhao, Huan Wang,<br>
  Shuigen Wang, Qinglin Liu, Chenyang Wang, Shengping Zhang and Xiangyang Ji
</p>

<p align="center">
  <a href="https://weiyu0726.github.io/midivla/"><strong>Project</strong></a>
  &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2612.16918"><strong>arXiv</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/papers/2612.16918"><strong>Hugging Face Papers</strong></a>
</p>

![MiDiVLA learns a coarse action representation from video transitions and uses it to pretrain robot policies.](assets/teaser.png)

MiDiVLA turns a pair of video frames into nine coarse action tokens for VLA pretraining. Two perturbation studies showed that motion can span several scales and guided our choice of the first scale (S1) as the action bottleneck.

## Installation

Run the commands from the repository root on Linux. The action tokenizer uses PyTorch. The policy uses JAX. Install the environment for the stage you want to run.

**Action tokenizer** · Train on video frames or export action labels.

```bash
conda create -n midivla-tokenizer python=3.10 pip -y
conda activate midivla-tokenizer
python -m pip install -e '.[train]'
```

**VLA policy** · Prepare visual tokens, inspect a training batch, or train the policy. Git is required to install the pinned `tux` dependency.

```bash
conda create -n midivla-policy python=3.10 pip -y
conda activate midivla-policy
python -m pip install -r policy/requirements.txt
```

For NVIDIA GPU training, also run `python -m pip install 'jax[cuda12]==0.6.2'` in the policy environment.

**Check the installation on CPU.** Download the SentencePiece vocabulary and run the policy loader on the included sample. The output should show `target_count: 9`. This check works before you download any model weights.

```bash
mkdir -p checkpoints/lwm
export TOKENIZER="$PWD/checkpoints/lwm/tokenizer.model"
curl -fL https://huggingface.co/LargeWorldModel/LWM-Chat-1M-Jax/resolve/main/tokenizer.model -o "$TOKENIZER"
JAX_PLATFORMS=cpu python policy/inspect_batch.py --dataset examples/blue_cup/all_scales.jsonl \
  --tokenizer "$TOKENIZER" --target-scale S1
```

## Prepare video data

### 1. Extract RGB frames for tokenizer training

Keep one camera view and one numbered frame sequence per episode. The tokenizer samples three frames from each sequence and needs only the images. Organize your extracted frames under a root for each dataset.

| Dataset | Example path beneath its root |
| --- | --- |
| [Something-Something V2](https://www.qualcomm.com/developer/software/something-something-v-2-dataset/downloads) | `12345/frame_000001.jpg` |
| [EgoDex](https://github.com/apple-aiml-research/ml-egodex) | `pick_up_cup/episode_0001/frame_000001.jpg` |
| [BridgeData V2](https://rail-berkeley.github.io/bridgedata/) | `bridge-train.tfrecord-00000-of-01024/episode_0001/frame_000001.jpg` |

For example, to prepare a Something-Something V2 clip, extract every frame in order with FFmpeg. Repeat for each clip. With the default sampling gaps, an SSv2 or EgoDex sequence needs at least 56 frames and a Bridge sequence needs at least 19.

```bash
mkdir -p data/ssv2/12345
ffmpeg -i /path/to/12345.webm -map 0:v:0 -vsync 0 -q:v 2 data/ssv2/12345/frame_%06d.jpg
```

If you are training your own tokenizer, activate `midivla-tokenizer` and run the following command on the prepared corpus. Checkpoints are written as `vae.<step>.pt`. If you already have compatible MiDiVLA weights, continue with step 2. [Mixed datasets and frame-gap settings](configs/tokenizer/README.md)

```bash
conda activate midivla-tokenizer
python train_tokenizer.py --dataset-name sthv2 --dataset-root data/ssv2 \
  --constraint-scale S1 --output-dir runs/tokenizer
```

### 2. Export action labels for VLA pretraining

Prepare a JSONL file with one row per transition. Choose a starting frame with a valid later frame in the same episode. The exporter finds the later frame by adding `--offset` to the number in the filename.

| Input field | What to store |
| --- | --- |
| `file_path` | Path to the starting frame relative to `--image-root`, e.g. `12345/frame_000001.jpg`. |
| `instruction` | Task description, e.g. `Move the blue cup.` |
| `vision` | The 256 visual IDs produced by the frozen VQGAN for **the starting frame**. |

The blue-cup example includes [a complete input row](examples/blue_cup/transition.jsonl). For your own images, start with paths and instructions, then [compute the visual IDs](examples/blue_cup/README.md#prepare-visual-ids-for-your-own-frames).

Try the exporter on the two included frames using your trained MiDiVLA tokenizer. Here `--offset 1` pairs `frame_01.webp` with `frame_02.webp`.

```bash
conda activate midivla-tokenizer
export MIDIVLA_CHECKPOINT=/path/to/your/vae.pt
python export_bridge.py --checkpoint "$MIDIVLA_CHECKPOINT" \
  --image-root examples/blue_cup --input-file examples/blue_cup/transition.jsonl \
  --offset 1 --output-file outputs/blue_cup.jsonl --device cpu
```

Every output row retains **all three scales** in `delta1` (9 IDs), `delta2` (16) and `delta3` (25). The `delta` field holds all 50 in order. To label your corpus, change the image root, input JSONL, frame offset and output path. [Example export](examples/blue_cup/all_scales.jsonl)

### 3. Pretrain on the exported corpus

Activate the policy environment and point it at your full export, the SentencePiece vocabulary, and the base model's streaming parameters. Download the `params` file from the [LWM-Chat-1M-Jax checkpoint](https://huggingface.co/LargeWorldModel/LWM-Chat-1M-Jax/tree/main).

```bash
conda activate midivla-policy
export DATASET=/path/to/exported-corpus.jsonl
export TOKENIZER="$PWD/checkpoints/lwm/tokenizer.model"
export CHECKPOINT=/path/to/lwm/params
export OUTPUT_DIR="$PWD/runs/pretrain-s1"
bash policy/pretrain.sh S1
```

The paper trains on S1. To train on `S2`, `S1+S3` or `all`, change the last argument and use a new output directory. The same JSONL serves each run. [Policy configuration](policy/README.md)

For robot fine-tuning, we use the dataset provided by LAPA ([Ye et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/45d74e190008c7bff2845ffc8e3facd3-Abstract-Conference.html)).

[SimplerEnv evaluation](evaluation/README.md) · [Acknowledgments and upstream license](THIRD_PARTY_NOTICES.md)

## Citation

```bibtex
@article{midivla,
  author  = {Weiyu Zhao and Haozhe Xie and Shuo Yang and Sizhe Zhao and
             Huan Wang and Shuigen Wang and Qinglin Liu and Chenyang Wang and
             Shengping Zhang and Xiangyang Ji},
  title   = {MiDiVLA Pretraining Vision-Language-Action Models with
             Multi-Scale Decoupled Latent Actions from Internet Videos},
  journal = {arXiv 2612.16918},
  year    = {2026}
}
```
