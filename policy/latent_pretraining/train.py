import os
import pprint

import absl.logging as logging
from absl.app import run
import flax
from flax.serialization import from_bytes, from_state_dict, to_state_dict
from flax.training.train_state import TrainState
from flax.traverse_util import empty_node, flatten_dict, unflatten_dict
import jax
import jax.numpy as jnp
from jax.experimental.pjit import pjit
from jax.sharding import PartitionSpec as PS
import msgpack
from tqdm import tqdm, trange
import tux
from tux import (
    JaxDistributedConfig, JaxRNG, OptimizerFactory, StreamingCheckpointer,
    cross_entropy_loss_and_accuracy, define_flags_with_default, get_float_dtype_by_name,
    get_mask, global_norm, make_shard_and_gather_fns, match_partition_rules, next_rng,
    set_random_seed, with_sharding_constraint,
)
from tux.utils import open_file

from latent_pretraining.data import DatasetFactory
from latent_pretraining.delta_llama import FlaxDeltaLaMAForCausalLMModule
from latent_pretraining.delta_llama_action import FlaxDeltaActionLaMAForCausalLMModule, VideoLLaMAConfig
from latent_pretraining.llama import FlaxLLaMAForCausalLMModule, LLaMAConfig
from latent_pretraining.llama_action import FlaxActionLaMAForCausalLMModule
from latent_pretraining.scale_targets import configure_scale_dataset
from latent_pretraining.vision_llama import FlaxVideoLLaMAForCausalLMModule


# Head order follows the logits returned by each Flax model. Non-text heads also
# supply the model's input masks, in the same order.
MODELS = {
    "text": (FlaxLLaMAForCausalLMModule, ("text",)),
    "vision,text": (FlaxVideoLLaMAForCausalLMModule, ("vision", "text")),
    "vision,text,delta": (FlaxDeltaLaMAForCausalLMModule, ("vision", "text", "delta")),
    "vision,action": (FlaxActionLaMAForCausalLMModule, ("vision", "text", "action")),
    "vision,action,delta": (FlaxDeltaActionLaMAForCausalLMModule, ("vision", "text", "delta", "action")),
}

FLAGS, FLAGS_DEF = define_flags_with_default(
    modality='text',
    use_data_sharded_loader=True,
    seed=42,
    mesh_dim='1,-1,1,1',
    dtype='fp32',
    total_steps=10000,
    load_llama_config='',
    update_llama_config='',
    load_checkpoint='',
    load_dataset_state='',
    log_freq=10,
    eval_log_freq=10,
    save_model_freq=0,
    save_milestone_freq=0,
    eval_steps=0,
    tokenizer=VideoLLaMAConfig.get_tokenizer_config(),
    train_dataset=DatasetFactory.get_default_config(),
    eval_dataset=DatasetFactory.get_default_config(),
    unseen_eval_dataset=DatasetFactory.get_default_config(),
    optimizer=OptimizerFactory.get_default_config(),
    checkpointer=StreamingCheckpointer.get_default_config(),
    llama=VideoLLaMAConfig.get_default_config(),
    logger=tux.WandBLogger.get_default_config(),
    log_all_worker=False,
    jax_distributed=JaxDistributedConfig.get_default_config(),
    autoresume=False,
    delta_tokens=0,
    target_scale='',
    freeze=0,
    mse_loss=1,
)


def l1_loss(predicted_logits, true_tokens, valid=None):
    """Mean per-sequence sum of absolute errors in the action bin indices."""
    distances = jnp.abs(jnp.argmax(predicted_logits, axis=-1) - true_tokens)
    if valid is not None:
        distances = distances * valid
    return jnp.mean(jnp.sum(distances, axis=-1))


def token_objective(logits, batch, target_scale, *, evaluation=False):
    """Score each output head and select the training objective for this batch."""
    targets, weights = batch["target_tokens"], batch["loss_masks"]
    if len(logits) == 1:
        loss, accuracy = cross_entropy_loss_and_accuracy(logits["text"], targets, weights)
        return loss, {"acc": accuracy}

    masks = {head: batch[f"target_{head}_masks"] for head in logits if head != "text"}
    metrics = {}
    text_positions = 1.0 - masks["vision"]
    for head in ("delta", "action"):
        if head in masks:
            text_positions = text_positions * (1.0 - masks[head])

    text_weights = weights * text_positions
    if len(masks) == 2 and ("action" in masks or not target_scale):
        # The original three-head objectives also scored language at action/delta
        # positions, using target ID zero there. Preserve those legacy metrics.
        extra = masks["action"] if "action" in masks else masks["delta"]
        text_weights = weights * (1.0 - masks["vision"] * (1.0 - extra))

    for head, head_logits in logits.items():
        positions = text_positions if head == "text" else masks[head]
        head_targets = jnp.where(positions, targets, 0)
        head_weights = text_weights if head == "text" else weights * positions
        loss, accuracy = cross_entropy_loss_and_accuracy(head_logits, head_targets, head_weights)
        metrics[f"{head}_loss"] = loss
        metrics[f"{head}_acc"] = accuracy
        if evaluation and head == "action":
            metrics["action_l1_loss"] = l1_loss(head_logits, head_targets, head_weights)

    if "action" in logits:
        loss = metrics["action_loss"]
    elif "delta" in logits:
        loss = metrics["delta_loss"]
        if not target_scale:
            loss = 0.99 * loss + 0.01 * metrics["text_loss"]
    else:
        loss = metrics["text_loss"]
    return loss, metrics


def evaluation_metrics(loss, metrics, *, unseen):
    """Report just action scores on the unseen robot split, as in the original trainer."""
    prefix = "unseen_eval_" if unseen else "eval_"
    result = {prefix + "loss": loss}
    for name, value in metrics.items():
        if unseen and "action_loss" in metrics and not name.startswith("action_"):
            continue
        if name.endswith("_acc"):
            name = name.removesuffix("_acc") + "_accuracy"
        result[prefix + name] = value
    return result


def main(argv):
    JaxDistributedConfig.initialize(FLAGS.jax_distributed)
    variant = tux.get_user_flags(FLAGS, FLAGS_DEF)
    flags_config_dict = tux.user_flags_to_config_dict(FLAGS, FLAGS_DEF)

    logger = tux.WandBLogger(
        config=FLAGS.logger,
        variant=variant,
        enable=FLAGS.log_all_worker or (jax.process_index() == 0),
    )
    set_random_seed(FLAGS.seed)

    if jax.process_index() == 0:
        output_dir = logger.output_dir
    else:
        output_dir = os.path.join(logger.output_dir, logger.experiment_id)

    try:
        llama_cls, heads = MODELS[FLAGS.modality]
    except KeyError as error:
        raise ValueError(f"Unsupported modality: {FLAGS.modality}") from error
    config_cls = LLaMAConfig if heads == ("text",) else VideoLLaMAConfig
    input_heads = tuple(head for head in heads if head != "text")

    mesh = config_cls.get_jax_mesh(FLAGS.mesh_dim)
    node_info = config_cls.get_ranks_and_size(mesh)

    tokenizer = config_cls.get_tokenizer(FLAGS.tokenizer)
    dataset = DatasetFactory.load_dataset(
        configure_scale_dataset(FLAGS.train_dataset, FLAGS.target_scale), tokenizer, node_info=node_info
    )
    if FLAGS.autoresume and tux.check_exists(output_dir):
        logging.info('Found existing output. Resuming dataset from latest checkpoint...')
        resume_path = f"{output_dir}/dataset.pkl"
        dataset.load_state_dict(tux.load_pickle(resume_path))
    elif FLAGS.load_dataset_state != '':
        dataset.load_state_dict(tux.load_pickle(FLAGS.load_dataset_state))

    if FLAGS.eval_steps > 0:
        eval_dataset = DatasetFactory.load_dataset(
            configure_scale_dataset(FLAGS.eval_dataset, FLAGS.target_scale), dataset.tokenizer, node_info=node_info)
        eval_iterator = iter(eval_dataset)
        unseen_eval_dataset = DatasetFactory.load_dataset(
            configure_scale_dataset(FLAGS.unseen_eval_dataset, FLAGS.target_scale), dataset.tokenizer, node_info=node_info)
        unseen_eval_iterator = iter(unseen_eval_dataset)

    seq_length = dataset.seq_length

    if FLAGS.load_llama_config != '':
        llama_config = config_cls.load_config(FLAGS.load_llama_config)
        updates = config_cls(**FLAGS.llama)
        llama_config.update(dict(
            remat_block=updates.remat_block,
            remat_attention=updates.remat_attention,
            remat_mlp=updates.remat_mlp,
            scan_attention=updates.scan_attention,
            scan_mlp=updates.scan_mlp,
            scan_query_chunk_size=updates.scan_query_chunk_size,
            scan_key_chunk_size=updates.scan_key_chunk_size,
            scan_mlp_chunk_size=updates.scan_mlp_chunk_size,
            scan_layers=updates.scan_layers,
            param_scan_axis=updates.param_scan_axis,
        ))
    else:
        llama_config = config_cls(**FLAGS.llama)

    if FLAGS.update_llama_config != '':
        llama_config.update(dict(eval(FLAGS.update_llama_config)))

    llama_config.update(dict(
        bos_token_id=dataset.tokenizer.bos_token_id,
        eos_token_id=dataset.tokenizer.eos_token_id,
    ))
    if llama_config.vocab_size < dataset.vocab_size:
        llama_config.update(dict(vocab_size=dataset.vocab_size))
    llama_config.update(dict(mesh_dim=FLAGS.mesh_dim))

    model = llama_cls(
        llama_config, dtype=get_float_dtype_by_name(FLAGS.dtype)
    )

    optimizer, optimizer_info = OptimizerFactory.get_optimizer(
        FLAGS.optimizer,
        get_mask(config_cls.get_weight_decay_exclusions()),
        None,
    )

    def create_trainstate_from_params(params):
        return TrainState.create(params=params, tx=optimizer, apply_fn=None)

    def init_fn(rng):
        rng_generator = JaxRNG(rng)
        shape = (512, seq_length)
        params = model.init(
            input_ids=jnp.zeros(shape, dtype=jnp.int32),
            position_ids=jnp.zeros(shape, dtype=jnp.int32),
            attention_mask=jnp.ones(shape, dtype=jnp.int32),
            rngs=rng_generator(llama_config.rng_keys()),
            **{f"{head}_masks": jnp.zeros(shape, dtype=bool) for head in input_heads},
        )
        return create_trainstate_from_params(params)

    def forward_objective(params, batch, rngs, *, evaluation):
        logits = model.apply(
            params,
            batch["input_tokens"],
            **{f"{head}_masks": batch[f"input_{head}_masks"] for head in input_heads},
            deterministic=evaluation,
            rngs=rngs,
        ).logits
        head_logits = dict(zip(heads, (logits,) if not input_heads else logits, strict=True))
        return token_objective(head_logits, batch, FLAGS.target_scale, evaluation=evaluation)

    def train_step(train_state, rng, batch):
        rng_generator = JaxRNG(rng)
        batch = with_sharding_constraint(batch, PS(('dp', 'fsdp'), 'sp'))
        rngs = rng_generator(llama_config.rng_keys())

        def loss_fn(params):
            return forward_objective(params, batch, rngs, evaluation=False)

        (loss, loss_metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(train_state.params)
        train_state = train_state.apply_gradients(grads=grads)
        metrics = dict(
            loss=loss,
            learning_rate=optimizer_info['learning_rate_schedule'](train_state.step),
            param_norm=global_norm(train_state.params),
            gradient_norm=global_norm(grads),
            **loss_metrics,
        )
        return train_state, rng_generator(), metrics

    def eval_step(train_state, rng, batch, unseen):
        rng_generator = JaxRNG(rng)
        batch = with_sharding_constraint(batch, PS(('dp', 'fsdp'), 'sp'))
        loss, scores = forward_objective(
            train_state.params, batch, rng_generator(llama_config.rng_keys()), evaluation=True
        )
        return rng_generator(), evaluation_metrics(loss, scores, unseen=unseen)

    train_state_shapes = jax.eval_shape(init_fn, next_rng())
    train_state_partition = match_partition_rules(
        config_cls.get_partition_rules(llama_config.scan_layers, llama_config.param_scan_axis), train_state_shapes
    )

    shard_fns, gather_fns = make_shard_and_gather_fns(
        train_state_partition, train_state_shapes
    )
    checkpointer = StreamingCheckpointer(
        FLAGS.checkpointer, logger.output_dir,
        enable=jax.process_index() == 0,
    )

    sharded_init_fn = pjit(
        init_fn,
        in_shardings=PS(),
        out_shardings=train_state_partition
    )

    sharded_create_trainstate_from_params = pjit(
        create_trainstate_from_params,
        in_shardings=(train_state_partition.params, ),
        out_shardings=train_state_partition,
        donate_argnums=(0, ),
    )

    if FLAGS.use_data_sharded_loader:
        batch_spec = PS(('dp', 'fsdp'), 'sp')
    else:
        batch_spec = PS()
    sharded_train_step = pjit(
        train_step,
        in_shardings=(train_state_partition, PS(), batch_spec),
        out_shardings=(train_state_partition, PS(), PS()),
        donate_argnums=(0, 1),
    )

    sharded_eval_step = pjit(
        eval_step,
        static_argnums=(3,),
        in_shardings=(train_state_partition, PS(), batch_spec),
        out_shardings=(PS(), PS()),
        donate_argnums=(1,),
    )

    def load_checkpoint(path, target=None, shard_fns=None, remove_dict_prefix=None, max_buffer_size=0):
        if shard_fns is not None:
            shard_fns = flatten_dict(
                to_state_dict(shard_fns)
            )
        if remove_dict_prefix is not None:
            remove_dict_prefix = tuple(remove_dict_prefix)
        flat_state = {}
        with open_file(path) as fin:
            # 83886080 bytes = 80 MB, which is 16 blocks on GCS
            unpacker = msgpack.Unpacker(fin, read_size=83886080, max_buffer_size=max_buffer_size)
            for key, value in unpacker:
                key = tuple(key)
                if remove_dict_prefix is not None:
                    if key[:len(remove_dict_prefix)] == remove_dict_prefix:
                        key = key[len(remove_dict_prefix):]
                    else:
                        continue
                tensor = from_bytes(None, value)
                if shard_fns is not None:
                    tensor = shard_fns[key](tensor)
                flat_state[key] = tensor

        if target is not None:
            flattened_target = flatten_dict(
                to_state_dict(target), keep_empty_nodes=True
            )
            for key, value in flattened_target.items():
                if key not in flat_state and value == empty_node:
                    flat_state[key] = value
                elif key not in flat_state:
                    initializer = jax.nn.initializers.lecun_normal()

                    tensor = initializer(jax.random.PRNGKey(0), value.shape, dtype=value.dtype)
                    flat_state[key] = tensor

        train_state = unflatten_dict(flat_state)
        if target is None:
            return train_state

        return from_state_dict(target, train_state)

    def save_checkpoint(train_state, milestone=False):
        step = int(jax.device_get(train_state.step))
        metadata = dict(
            step=step,
            variant=variant,
            flags=flags_config_dict,
            llama_config=llama_config.to_dict(),
        )
        checkpointer.save_all(
            train_state=train_state,
            gather_fns=gather_fns,
            metadata=metadata,
            dataset=dataset.get_state_dict(),
            milestone=milestone,
        )

    with mesh:
        train_state, restored_params = None, None

        if FLAGS.autoresume and tux.check_exists(output_dir):
            logging.info('Found existing output. Resuming model from latest checkpoint...')
            resume_path = f"trainstate::{output_dir}/streaming_train_state"
            train_state, restored_params = checkpointer.load_trainstate_checkpoint(
                resume_path, train_state_shapes, shard_fns, max_buffer_size=32 * 2 ** 30
            )
        elif FLAGS.load_checkpoint != '':
            params_target = train_state_shapes.params['params']
            params_shard_fns = shard_fns.params['params']
            load_type, load_path = FLAGS.load_checkpoint.split('::', 1)
            train_state = None
            restored_params = None
            if load_type == 'trainstate':
                train_state = load_checkpoint(
                    path=load_path,
                    target=train_state_shapes,
                    shard_fns=shard_fns,
                    max_buffer_size=32 * 2 ** 30,
                )
            elif load_type == 'trainstate_params':
                # Load the params part of the train state in the streaming format
                restored_params = load_checkpoint(
                    path=load_path,
                    target=params_target,
                    shard_fns=params_shard_fns,
                    remove_dict_prefix=('params', 'params'),
                    max_buffer_size=32 * 2 ** 30,
                )
                restored_params = flax.core.frozen_dict.freeze(
                    {'params': restored_params}
                )
            elif load_type == 'params':
                # Load the params in the streaming format
                restored_params = load_checkpoint(
                    path=load_path,
                    target=params_target,
                    shard_fns=params_shard_fns,
                    max_buffer_size=32 * 2 ** 30
                )
                restored_params = flax.core.frozen_dict.freeze(
                    {'params': restored_params}
                )

        if train_state is None and restored_params is None:
            # Initialize from scratch
            train_state = sharded_init_fn(next_rng())
        elif train_state is None and restored_params is not None:
            # Restore from params but initialize train_state
            train_state = sharded_create_trainstate_from_params(restored_params)
            del restored_params

        start_step = int(jax.device_get(train_state.step))

        if FLAGS.save_model_freq > 0:
            save_checkpoint(train_state)

        sharded_rng = next_rng()

        step_counter = trange(start_step, FLAGS.total_steps, ncols=0)
        for step, (batch, dataset_metrics) in zip(step_counter, dataset):
            train_state, sharded_rng, metrics = sharded_train_step(
                train_state, sharded_rng, batch
            )
            if step % FLAGS.log_freq == 0:
                if FLAGS.eval_steps > 0 and step % FLAGS.eval_log_freq == 0:
                    eval_metric_list = []
                    for _ in range(FLAGS.eval_steps):
                        eval_batch, _ = next(eval_iterator)
                        sharded_rng, eval_metrics = sharded_eval_step(
                            train_state, sharded_rng, eval_batch, False
                        )
                        eval_metrics = jax.device_get(eval_metrics)
                        unseen_batch, _ = next(unseen_eval_iterator)
                        sharded_rng, unseen_metrics = sharded_eval_step(
                            train_state, sharded_rng, unseen_batch, True
                        )
                        eval_metrics.update(jax.device_get(unseen_metrics))
                        eval_metric_list.append(eval_metrics)
                    metrics.update(jax.tree_util.tree_map(
                        lambda *values: jnp.mean(jnp.stack(values)), *eval_metric_list
                    ))

                log_metrics = {"step": step}
                log_metrics.update(metrics)
                log_metrics.update(dataset_metrics)
                log_metrics = jax.device_get(log_metrics)
                logger.log(log_metrics)
                tqdm.write("\n" + pprint.pformat(log_metrics) + "\n")

            if FLAGS.save_milestone_freq > 0 and (step + 1) % FLAGS.save_milestone_freq == 0:
                save_checkpoint(train_state, milestone=True)
            elif FLAGS.save_model_freq > 0 and (step + 1) % FLAGS.save_model_freq == 0:
                save_checkpoint(train_state)

        if FLAGS.save_model_freq > 0:
            save_checkpoint(train_state)


if __name__ == "__main__":
    run(main)
