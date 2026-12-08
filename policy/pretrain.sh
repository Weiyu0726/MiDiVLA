#!/usr/bin/env bash
set -euo pipefail
if [[ -z "${1:-}" ]]; then
  echo "Usage: bash policy/pretrain.sh {S1|S2|S3|S1+S3|all} [trainer flags]" >&2
  exit 2
fi
scale=$1
shift
: "${DATASET:?Path to the all-scale JSONL archive}"
: "${TOKENIZER:?Path to the SentencePiece tokenizer.model}"
: "${CHECKPOINT:?Path to the LWM streaming params file}"
: "${OUTPUT_DIR:?Directory for this run}"
policy_dir=$(cd -- "$(dirname -- "$0")" && pwd)
export PYTHONPATH="$policy_dir${PYTHONPATH:+:$PYTHONPATH}"
exec python -u -m latent_pretraining.train \
  --modality=vision,text,delta --target_scale="$scale" \
  --mesh_dim="${MESH_DIM:-1,-1,1,1}" --dtype=bf16 --load_llama_config=7b \
  --load_checkpoint="params::$CHECKPOINT" --tokenizer.vocab_file="$TOKENIZER" \
  --update_llama_config="dict(delta_vocab_size=128,theta=50000000,scan_layers=True)" \
  --llama.delta_vocab_size=128 --optimizer.type=adamw \
  --optimizer.adamw_optimizer.lr=2.5e-5 --optimizer.adamw_optimizer.end_lr=2.5e-5 \
  --optimizer.adamw_optimizer.weight_decay=0 --optimizer.adamw_optimizer.lr_warmup_steps=0 \
  --train_dataset.type=json_vision_delta \
  --train_dataset.delta_vision_text_processor.max_n_frames=1 \
  --train_dataset.json_delta_dataset.path="$DATASET" \
  --train_dataset.json_delta_dataset.seq_length="${SEQ_LENGTH:-400}" \
  --train_dataset.json_delta_dataset.batch_size="${BATCH_SIZE:-256}" \
  --total_steps="${STEPS:-18000}" --save_milestone_freq="${STEPS:-18000}" \
  --checkpointer.save_optimizer_state=False --eval_steps=0 \
  --logger.project_id=midivla --logger.experiment_id="pretrain-$scale" \
  --logger.output_dir="$OUTPUT_DIR" --logger.online=False "$@"
