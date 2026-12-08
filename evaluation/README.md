# SimplerEnv · Bridge visual matching

Use this entry point with a fine-tuned 7B robot policy and its matching tokenizer and action bins. The evaluator is provided by the LAPA checkout, including its JAX samplers, SimplerEnv policy adapter, ManiSkill2 real-to-sim environments and scene assets. Activate the environment where that fork is installed. [LAPA installation and evaluation](https://github.com/LatentActionPretraining/LAPA#simpler)

Preview the four commands from the MiDiVLA directory.

```bash
python evaluation/simpler_bridge.py \
  --lapa-root "$LAPA_ROOT" --checkpoint "$POLICY_CHECKPOINT" \
  --tokenizer "$TOKENIZER" --vqgan "$VQGAN" --action-bins "$ACTION_BINS" \
  --action-vocab-size 245 --output-dir outputs/simpler --dry-run
```

Use the action-head size recorded for your checkpoint. The archived Bridge launcher uses **245**. The default configuration in `policy/finetune.sh` uses **256**. Both use a 128-entry latent vocabulary and seven executable action tokens. The default `--tokens-per-delta 9` matches S1. Supply the local streaming-parameters file path for `--checkpoint` and the bin-edge CSV used for robot fine-tuning for `--action-bins`.

Remove `--dry-run` on a configured simulation host to run all four tasks. Select a subset with e.g. `--tasks carrot spoon`. The original episode range `0 24` evaluates IDs 0 through 23. Use `--episodes 0 25` for IDs 0 through 24. The simulator appends summaries to `evaluation_results.txt` and writes rollout videos under `rollouts/` inside the selected output directory.

| Task | Scene | Episode steps |
| --- | --- | --- |
| `stack-cubes` · green cube on yellow cube | Bridge tabletop | 60 |
| `carrot` · carrot on plate | Bridge tabletop | 60 |
| `spoon` · spoon on tablecloth | Bridge tabletop | 60 |
| `eggplant` · eggplant in basket | Bridge sink | 120 |

The launcher preserves the source configuration for robot pose, scene overlays, 5 Hz control and 500 Hz simulation. It targets `SimplerEnv/simpler_env/main_inference_lapa.py` in the LAPA tree.
