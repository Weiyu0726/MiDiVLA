"""Display the supervised positions of an actual VLA pretraining batch."""
import argparse
import json

from latent_pretraining.data import DatasetFactory
from latent_pretraining.llama import LLaMATokenizer
from latent_pretraining.scale_targets import configure_scale_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Full all-scale JSONL archive")
    parser.add_argument("--tokenizer", required=True, help="LWM SentencePiece tokenizer.model")
    parser.add_argument("--target-scale", required=True, help="S1, S2, S3, a combination such as S1+S3, or all")
    parser.add_argument("--seq-length", type=int, default=400)
    args = parser.parse_args()
    config = DatasetFactory.get_default_config()
    config.type = "json_vision_delta"
    config.delta_vision_text_processor.max_n_frames = 1
    config.json_delta_dataset.update(dict(
        path=args.dataset, batch_size=1, seq_length=args.seq_length, use_data_sharded_loader=False
    ))
    config = configure_scale_dataset(config, args.target_scale)
    tokenizer = LLaMATokenizer(vocab_file=args.tokenizer)
    dataset = DatasetFactory.load_dataset(config, tokenizer, node_info={})
    batch, metrics = next(iter(dataset))
    positions = batch["loss_masks"][0].nonzero()[0]
    if not (batch["loss_masks"][0] == batch["target_delta_masks"][0]).all():
        raise RuntimeError("Loss mask and selected delta positions disagree")
    print(json.dumps({
        "file_offset": metrics["dataset_file_loc"],
        "target_scale": config.delta_vision_text_processor.target_scale,
        "target_count": len(positions),
        "target_ids": batch["target_tokens"][0, positions].tolist(),
        "target_positions": positions.tolist(),
    }, indent=2))


if __name__ == "__main__":
    main()
