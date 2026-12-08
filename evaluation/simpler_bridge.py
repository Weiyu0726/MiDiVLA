"""Evaluate a fine-tuned MiDiVLA policy with the LAPA-compatible SimplerEnv adapter."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


TASKS = {
    "stack-cubes": "StackGreenCubeOnYellowCubeBakedTexInScene-v0",
    "carrot": "PutCarrotOnPlateInScene-v0",
    "spoon": "PutSpoonOnTableClothInScene-v0",
    "eggplant": "PutEggplantInBasketScene-v0",
}


def path_value(value):
    return Path(value).expanduser().resolve()


def command(args, task, simulator):
    sink = task == "eggplant"
    x, y = ("0.127", "0.06") if sink else ("0.147", "0.028")
    background = "bridge_sink.png" if sink else "bridge_real_eval_1.png"
    overlay = simulator / "ManiSkill2_real2sim/data/real_inpainting" / background
    config = (
        f"dict(delta_vocab_size=128,action_vocab_size={args.action_vocab_size},"
        "sample_mode='text',theta=50000000,max_sequence_length=32768,scan_attention=False,"
        "scan_query_chunk_size=128,scan_key_chunk_size=128,scan_mlp=False,"
        "scan_mlp_chunk_size=8192,scan_layers=True)"
    )
    return [
        sys.executable, str(simulator / "simpler_env/main_inference_lapa.py"),
        "--policy-model", "lapa", "--policy-setup", "widowx_bridge",
        "--ckpt-path", f"params::{args.checkpoint}", "--vocab-file", str(args.tokenizer),
        "--vqgan-checkpoint", str(args.vqgan), "--action-scale-file", str(args.action_bins),
        "--load-llama-config", "7b", "--update-llama-config", config,
        "--tokens-per-delta", str(args.tokens_per_delta), "--tokens-per-action", "7",
        "--env-name", TASKS[task], "--scene-name", "bridge_table_1_v2" if sink else "bridge_table_1_v1",
        "--robot", "widowx_sink_camera_setup" if sink else "widowx",
        "--rgb-overlay-path", str(overlay), "--control-freq", "5", "--sim-freq", "500",
        "--max-episode-steps", "120" if sink else "60",
        "--robot-init-x-range", x, x, "1", "--robot-init-y-range", y, y, "1",
        "--robot-init-rot-quat-center", "0", "0", "0", "1",
        "--robot-init-rot-rpy-range", "0", "0", "1", "0", "0", "1", "0", "0", "1",
        "--obj-variation-mode", "episode", "--obj-episode-range", *map(str, args.episodes),
        "--logging-dir", str(args.output_dir / "rollouts"),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lapa-root", required=True, type=path_value,
                        help="LAPA checkout containing SimplerEnv and latent_pretraining samplers")
    parser.add_argument("--checkpoint", required=True, type=path_value, help="Streaming policy params file")
    parser.add_argument("--tokenizer", required=True, type=path_value, help="SentencePiece tokenizer.model")
    parser.add_argument("--vqgan", required=True, type=path_value, help="VQGAN visual tokenizer checkpoint")
    parser.add_argument("--action-bins", required=True, type=path_value, help="Robot action bin edges CSV")
    parser.add_argument("--action-vocab-size", type=int, required=True, help="Size of this checkpoint's action head")
    parser.add_argument("--tokens-per-delta", type=int, default=9, help="Latent token count used in fine-tuning")
    parser.add_argument("--tasks", nargs="+", choices=tuple(TASKS), default=list(TASKS))
    parser.add_argument("--episodes", nargs=2, type=int, default=(0, 24), metavar=("START", "STOP"),
                        help="Half-open range of episode IDs; the original launch script uses 0 24")
    parser.add_argument("--output-dir", type=path_value, default=Path("outputs/simpler").resolve())
    parser.add_argument("--dry-run", action="store_true", help="Print commands without opening simulator or weights")
    args = parser.parse_args()
    if args.action_vocab_size < 1 or args.tokens_per_delta < 1:
        parser.error("Both vocabulary size and token count must be positive")
    if not 0 <= args.episodes[0] < args.episodes[1]:
        parser.error("--episodes needs 0 <= START < STOP")

    simulator = args.lapa_root / "SimplerEnv"
    commands = [command(args, task, simulator) for task in args.tasks]
    if args.dry_run:
        for argv in commands:
            print(shlex.join(argv))
        return

    assets = [args.checkpoint, args.tokenizer, args.vqgan, args.action_bins,
              simulator / "simpler_env/main_inference_lapa.py",
              args.lapa_root / "latent_pretraining/sampler_latent_action_pretrain.py"]
    assets.extend(Path(argv[argv.index("--rgb-overlay-path") + 1]) for argv in commands)
    for path in assets:
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    search_paths = [str(args.lapa_root), str(simulator)]
    if env.get("PYTHONPATH"):
        search_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(search_paths)
    for argv in commands:
        print(shlex.join(argv), flush=True)
        subprocess.run(argv, cwd=args.output_dir, env=env, check=True)


if __name__ == "__main__":
    main()
