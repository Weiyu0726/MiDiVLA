"""Train the three-scale dynamics tokenizer on extracted RGB frame sequences."""
import argparse
import json
import math
import tempfile
from pathlib import Path


GROUP_FLAGS = {"bridge": "bridge", "sthv2": "ssv2", "egodex": "egodex"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
RECIPE_DIR = Path(__file__).resolve().parent / "configs" / "tokenizer"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-name", choices=("sthv2", "egodex", "bridge_v2", "mixed"), required=True)
    parser.add_argument("--dataset-root", type=Path, help="Root of the single dataset or a pre-grouped mixed tree.")
    for group, flag in GROUP_FLAGS.items():
        parser.add_argument(f"--{flag}-root", dest=f"{group}_root", type=Path,
                            help=f"Extracted {group} dataset root for a mixed run.")
        parser.add_argument(f"--{flag}-offset", dest=f"{group}_offset", type=int,
                            help=f"Override the A to B gap for the {group} source.")
        parser.add_argument(f"--{flag}-third-gap", dest=f"{group}_third_gap", type=int, nargs=2,
                            metavar=("MIN", "MAX"), help=f"Override the B to C gaps for {group}.")
    parser.add_argument("--mix-weights", nargs="+", metavar="GROUP=WEIGHT",
                        help="Explicit per-batch group weights, e.g. bridge=1 sthv2=2. Overrides the EgoDex cap.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New or empty directory for this run.")
    parser.add_argument("--recipe", choices=("checkout", "manuscript"), default="checkout")
    parser.add_argument("--constraint-scale", choices=("S1", "S2", "S3"), default="S1")
    parser.add_argument("--degeneration-noise", type=float)
    parser.add_argument("--degeneration-weight", type=float)
    parser.add_argument("--composition-weight", type=float)
    parser.add_argument("--composition-start-step", type=int)
    parser.add_argument("--composition-ramp-steps", type=int)
    parser.add_argument("--offset", type=int, help="A to B frame gap. Applies to every group when set.")
    parser.add_argument("--third-gap", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help="Range of B to C frame gaps. Applies to every group when set.")
    parser.add_argument("--bridge-split", choices=("train", "test", "all"), default="train",
                        help="Select shards when using a native BridgeData V2 root.")
    parser.add_argument("--egodex-max-sample-ratio", type=float, default=0.15,
                        help="Maximum EgoDex fraction in a mixed batch. Set to zero to disable.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-train-steps", type=int, default=200005)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--save-results-every", type=int, default=10000)
    parser.add_argument("--save-model-every", type=int, default=10000)
    parser.add_argument("--log-offline", action="store_true", help="Record a local W&B run.")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved settings without training.")
    args = parser.parse_args()
    if min(args.batch_size, args.num_train_steps, args.save_results_every, args.save_model_every) < 1:
        parser.error("Batch size, number of steps, and save intervals must be positive.")
    if args.lr <= 0 or args.num_workers is not None and args.num_workers < 0:
        parser.error("Learning rate must be positive and worker count must be nonnegative.")
    if not 0 <= args.egodex_max_sample_ratio <= 1:
        parser.error("--egodex-max-sample-ratio must be in [0, 1].")
    source_roots = native_roots(args)
    if source_roots:
        if args.dataset_name != "mixed" or args.dataset_root or len(source_roots) < 2:
            parser.error("Standalone source roots require --dataset-name mixed and at least two roots; omit --dataset-root.")
    elif not args.dataset_root:
        parser.error("Supply --dataset-root or at least two native source roots for mixed training.")
    if args.mix_weights and args.dataset_name != "mixed":
        parser.error("--mix-weights requires --dataset-name mixed.")
    return args


def native_roots(args):
    return {g: getattr(args, f"{g}_root") for g in GROUP_FLAGS if getattr(args, f"{g}_root") is not None}


def mix_weights(specs):
    weights = {}
    for spec in specs or ():
        group, sep, value = spec.partition("=")
        if not sep or group not in GROUP_FLAGS or group in weights:
            raise ValueError(f"Invalid mixture entry: {spec!r}")
        weight = float(value)
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Mix weights must be positive finite numbers.")
        weights[group] = weight
    return weights


def build_mixed_view(destination, sources, split):
    """Index native sequence folders with relative-to-group links. Leave source data untouched."""
    for group, root in sources.items():
        root = root.expanduser().resolve(strict=True)
        group_dir = destination / group
        group_dir.mkdir(parents=True)
        if group == "sthv2":
            candidates = root.iterdir()
        else:
            containers = sorted(p for p in root.iterdir() if p.is_dir())
            if group == "bridge":
                splits = ("train", "test") if split == "all" else (split,)
                prefixes = tuple(f"bridge-{name}.tfrecord-" for name in splits)
                containers = [p for p in containers if p.name.startswith(prefixes)]
            candidates = (p for container in containers for p in container.iterdir())
        count = 0
        for sequence in sorted(candidates):
            if sequence.is_dir() and any(p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES for p in sequence.iterdir()):
                (group_dir / f"{count:08d}").symlink_to(sequence, target_is_directory=True)
                count += 1
        if count == 0:
            raise ValueError(f"No {group} sequences found in {root} (Bridge split: {split}).")


def prepare_run(args, sources, config_text):
    """Publish the config and complete mixed-frame index together after validation."""
    out = args.output_dir
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Choose an empty output directory for a new training run: {out}")
    with tempfile.TemporaryDirectory(dir=out.parent) as parent:
        staged = Path(parent) / "run"
        staged.mkdir()
        if sources:
            build_mixed_view(staged / "mixed-frames", sources, args.bridge_split)
        (staged / "run-config.json").write_text(config_text)
        staged.rename(out)


def resolve_recipe(args):
    settings = json.loads((RECIPE_DIR / f"{args.recipe}.json").read_text())
    for key in ("degeneration_noise", "degeneration_weight", "composition_weight",
                "composition_start_step", "composition_ramp_steps"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = value
    if not 0 <= settings["degeneration_noise"] <= 1:
        raise ValueError("Degeneration noise must be between 0 and 1.")
    if min(settings["degeneration_weight"], settings["composition_weight"], settings["composition_start_step"]) < 0:
        raise ValueError("Loss weights and the composition start step must be nonnegative.")
    if settings["composition_ramp_steps"] < 1:
        raise ValueError("The composition ramp must last at least one step.")
    settings["constraint_scale"] = args.constraint_scale
    return settings


def frame_sampling(args, recipe):
    presets = {}
    for group in ("bridge", "sthv2", "egodex"):
        bridge = group == "bridge"
        offset = args.offset if args.offset is not None else (10 if bridge else 30)
        source_offset = getattr(args, f"{group}_offset")
        if source_offset is not None:
            offset = source_offset
        gap = getattr(args, f"{group}_third_gap") or args.third_gap or (recipe["bridge_third_gap"] if bridge else [25, 35])
        if offset < 1 or gap[0] < 1 or gap[1] < gap[0]:
            raise ValueError("Frame gaps must be positive and MIN cannot exceed MAX.")
        presets[group] = {"offset": offset, "third_offset_range": tuple(gap)}
    if args.dataset_name == "mixed":
        return {"dataset_name": "generic", "dataset_split": "all", **presets["bridge"],
                "sequence_temporal_configs": presets}
    group = "bridge" if args.dataset_name == "bridge_v2" else args.dataset_name
    return {"dataset_name": args.dataset_name,
            "dataset_split": args.bridge_split if group == "bridge" else "all", **presets[group]}


def main():
    args = parse_args()
    recipe = resolve_recipe(args)
    sampling = frame_sampling(args, recipe)
    from laq_model.checkpoint import DEFAULT_MODEL_CONFIG

    model_config = dict(DEFAULT_MODEL_CONFIG)
    sources = native_roots(args)
    dataset_root = args.output_dir / "mixed-frames" if sources else args.dataset_root
    weights = mix_weights(args.mix_weights)
    if sources and weights and set(weights) != set(sources):
        raise ValueError("Explicit mix weights must cover each selected group.")
    run_config = {"effective_frame_root": dataset_root, "mix_weights": weights, "model_config": model_config, "recipe": recipe, "sampling": sampling,
                  "arguments": vars(args)}
    config_text = json.dumps(run_config, indent=2, default=str) + "\n"
    if args.dry_run:
        print(config_text)
        return
    if not sources and not dataset_root.is_dir():
        raise FileNotFoundError(f"Frame directory does not exist: {args.dataset_root}")
    if args.dataset_name == "mixed" and not sources:
        groups = {p.name for p in dataset_root.iterdir() if p.is_dir() and not p.name.startswith(".")}
        if len(groups) < 2 or not groups <= {"bridge", "sthv2", "egodex"}:
            raise ValueError("Mixed input needs two or three of the bridge/, sthv2/, egodex/ groups.")

    from laq_model import LAQTrainer, LatentActionQuantizationMultiScale
    from accelerate import PartialState
    from accelerate.utils import broadcast_object_list

    distributed = PartialState()
    status = [None]
    if distributed.is_main_process:
        try:
            prepare_run(args, sources, config_text)
        except (ValueError, OSError) as error:
            status[0] = str(error)
    broadcast_object_list(status)
    if status[0]:
        raise RuntimeError(status[0])

    model = LatentActionQuantizationMultiScale(**model_config)
    model.vq.degeneration_noise_ratio = recipe["degeneration_noise"]
    model.vq.degeneration_scale_index = int(recipe["constraint_scale"][1:]) - 1
    mixed_cap = None
    if args.dataset_name == "mixed" and not weights and args.egodex_max_sample_ratio > 0:
        mixed_cap = {"egodex": args.egodex_max_sample_ratio}
    trainer = LAQTrainer(
        model, model_config=model_config, num_train_steps=args.num_train_steps,
        batch_size=args.batch_size, folder=str(dataset_root), dataset_name=sampling["dataset_name"],
        dataset_split=sampling["dataset_split"], offsets=sampling["offset"],
        third_offset_range=sampling["third_offset_range"],
        sequence_temporal_configs=sampling.get("sequence_temporal_configs"),
        max_group_sample_ratios=mixed_cap, group_sample_weights=weights, lr=args.lr, wd=0.0, grad_accum_every=1,
        max_grad_norm=0.5, use_ema=False, results_folder=str(args.output_dir),
        save_results_every=args.save_results_every, save_model_every=args.save_model_every,
        dataloader_num_workers=args.num_workers, degeneration_loss_weight=recipe["degeneration_weight"],
        composition_final_weight=recipe["composition_weight"], composition_start_step=recipe["composition_start_step"],
        composition_ramp_steps=recipe["composition_ramp_steps"], log_offline=args.log_offline,
    )
    trainer.train()


if __name__ == "__main__":
    main()
