#!/usr/bin/env bash
set -euo pipefail
: "${DATASET:?Path to the robot action JSONL records}"
: "${TOKENIZER:?Path to the SentencePiece tokenizer.model}"
: "${CHECKPOINT:?Path to the pretrained VLA streaming params file}"
: "${OUTPUT_DIR:?Directory for this run}"
policy_dir=$(cd -- "$(dirname -- "$0")" && pwd)
export PYTHONPATH="$policy_dir${PYTHONPATH:+:$PYTHONPATH}"
image_flags=()
if [[ -n "${IMAGE_ROOT:-}" || -n "${VQGAN:-}" ]]; then
  : "${IMAGE_ROOT:?Path to the root of the robot images}"
  : "${VQGAN:?Path to the vision tokenizer weights}"
  image_flags+=(--train_dataset.delta_vision_action_processor.img_aug=True
    --train_dataset.delta_vision_action_processor.image_absolute_path="${IMAGE_ROOT%/}/"
    --train_dataset.delta_vision_action_processor.vqgan_checkpoint_path="$VQGAN")
fi
exec python -u -m latent_pretraining.train \
  --modality=vision,action,delta \
  --mesh_dim="${MESH_DIM:-1,-1,1,1}" --dtype=bf16 --load_llama_config=7b \
  --load_checkpoint="params::$CHECKPOINT" --tokenizer.vocab_file="$TOKENIZER" \
  --update_llama_config="dict(delta_vocab_size=128,action_vocab_size=256,theta=50000000,scan_layers=True)" \
  --llama.delta_vocab_size=128 --llama.action_vocab_size=256 --optimizer.type=adamw \
  --optimizer.adamw_optimizer.lr=2.5e-5 --optimizer.adamw_optimizer.end_lr=2.5e-5 \
  --optimizer.adamw_optimizer.weight_decay=0 --optimizer.adamw_optimizer.lr_warmup_steps=0 \
  --train_dataset.type=json_vision_delta_action \
  --train_dataset.delta_vision_action_processor.fields_from_example=fields \
  --train_dataset.delta_vision_action_processor.n_tokens_per_action=7 \
  --train_dataset.delta_vision_action_processor.n_tokens_per_delta=9 \
  --train_dataset.delta_vision_action_processor.max_n_frames=1 \
  --train_dataset.json_delta_action_dataset.path="$DATASET" \
  --train_dataset.json_delta_action_dataset.seq_length="${SEQ_LENGTH:-400}" \
  --train_dataset.json_delta_action_dataset.batch_size="${BATCH_SIZE:-128}" \
  --total_steps="${STEPS:-1500}" --save_milestone_freq="${STEPS:-1500}" \
  --checkpointer.save_optimizer_state=False --eval_steps=0 \
  --logger.project_id=midivla --logger.experiment_id=robot-finetune \
  --logger.output_dir="$OUTPUT_DIR" --logger.online=False "${image_flags[@]}" "$@"
