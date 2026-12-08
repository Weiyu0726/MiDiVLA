"""Choose VLA training targets from the unchanged multi-scale JSONL archive."""


# Slices refer to the canonical concatenation stored in "delta".
SCALES = {
    "S1": ("delta1", slice(0, 9)),
    "S2": ("delta2", slice(9, 25)),
    "S3": ("delta3", slice(25, 50)),
}


def normalize_scale(choice):
    names = choice.strip().upper().split("+")
    if names == ["ALL"]:
        return "ALL"
    if len(set(names)) != len(names) or not set(names).issubset(SCALES):
        raise ValueError(f"Invalid target scale {choice!r}. Use S1, S2, S3, a '+' combination, or all.")
    return "+".join(name for name in SCALES if name in names)


def read_ids(values, count, field):
    if not isinstance(values, list) or len(values) != count:
        raise ValueError(f"Expected {count} IDs in {field}")
    ids = []
    for value in values:
        if type(value) is int:
            token = value
        elif isinstance(value, str) and value.isascii() and value.isdecimal():
            token = int(value)
        else:
            raise ValueError(f"Invalid codebook ID {value!r} in {field}")
        if not 0 <= token < 128:
            raise ValueError(f"ID {token} outside the 128-entry codebook in {field}")
        ids.append(token)
    return ids


def select_ids(example, choice):
    """Preserve coarse-to-fine order and accept older concatenated archives."""
    selected = normalize_scale(choice)
    full = read_ids(example["delta"], 50, "delta") if "delta" in example else None
    ids = []
    for scale in SCALES if selected == "ALL" else selected.split("+"):
        field, span = SCALES[scale]
        if field in example:
            part = read_ids(example[field], span.stop - span.start, field)
            if full is not None and part != full[span]:
                raise ValueError(f"{field} disagrees with its slice in delta")
        elif full is not None:
            part = full[span]
        else:
            raise ValueError(f"Missing {field} and concatenated delta in archive")
        ids.extend(part)
    return ids


def configure_scale_dataset(config, choice):
    """Apply the same selection to every worker of the active data processor."""
    if not choice:
        return config
    selected = normalize_scale(choice)
    processors = {
        "json_vision_delta": config.delta_vision_text_processor,
        "json_vision_delta_action": config.delta_vision_action_processor,
    }
    if config.type not in processors:
        raise ValueError(f"target_scale requires a delta dataset, got {config.type!r}")
    processor = processors[config.type]
    processor.target_scale = selected
    names = SCALES if selected == "ALL" else selected.split("+")
    processor.n_tokens_per_delta = sum(
        SCALES[name][1].stop - SCALES[name][1].start for name in names
    )
    return config
