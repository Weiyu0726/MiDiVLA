# Blue-cup transition

`frame_01.webp` and `frame_02.webp` are the Before and After images from the blue-cup example in the paper's scale-perturbation figure. Both are 256 × 256. [Project figure](https://weiyu0726.github.io/midivla/#finding-two)

`transition.jsonl` is an input to the Bridge exporter. It points to the Before frame and uses a short demonstration instruction. The 256 IDs in `vision` were computed from the Before image with the LAPA VQGAN visual tokenizer. The exporter reads the next numbered frame with `--offset 1` to compute the action tokens. These are two different vocabularies.

`all_scales.jsonl` is the actual export produced on CPU with the EgoDex 8k tokenizer. The SHA-256 of that checkpoint is `3ee4c330bd276c762d9a726a038e64552b28ab78c7b737b97e3205c6c5040759`. This record demonstrates the training data format. The paper figure uses its own experimental checkpoints.

## Prepare visual IDs for your own frames

Start with a JSONL manifest containing `file_path` and `instruction` for each starting frame. The following example rebuilds the bundled input from its RGB image. Run it from the repository root in the JAX environment. The frozen `vqgan` checkpoint comes from [LWM-Chat-1M-Jax](https://huggingface.co/LargeWorldModel/LWM-Chat-1M-Jax/tree/main).

```bash
conda activate midivla-policy
mkdir -p checkpoints/lwm outputs
export VQGAN="$PWD/checkpoints/lwm/vqgan"
curl -fL https://huggingface.co/LargeWorldModel/LWM-Chat-1M-Jax/resolve/main/vqgan -o "$VQGAN"

export IMAGE_ROOT=examples/blue_cup
export METADATA=outputs/blue_cup_metadata.jsonl
export TRANSITIONS=outputs/blue_cup_input.jsonl
printf '%s\n' '{"file_path":"frame_01.webp","instruction":"Move the blue cup."}' > "$METADATA"
```

```bash
PYTHONPATH=policy python - <<'PY'
import json
import os
from pathlib import Path

from latent_pretraining.data import encode_images, get_preprocessor, process_images_batch
from latent_pretraining.vqgan import VQGAN

image_root = Path(os.environ["IMAGE_ROOT"])
model = VQGAN(os.environ["VQGAN"])
preprocess = get_preprocessor(image_aug=False)
with open(os.environ["METADATA"], encoding="utf-8") as rows, open(
    os.environ["TRANSITIONS"], "w", encoding="utf-8"
) as output:
    for line in rows:
        record = json.loads(line)
        image = process_images_batch([str(image_root / record["file_path"])], preprocess)
        ids = encode_images(model, image)[0].reshape(-1).tolist()
        assert len(ids) == 256
        record["vision"] = ids
        print(json.dumps(record, ensure_ascii=False), file=output)
PY
```

Pass `"$TRANSITIONS"` to the action exporter's `--input-file` and the same `"$IMAGE_ROOT"` to `--image-root`. For a new corpus, set the three data paths to your own frame directory, two-field manifest, and output JSONL. Each row needs a later frame at your chosen offset. [Export action labels](../../README.md#2-export-action-labels-for-vla-pretraining)
