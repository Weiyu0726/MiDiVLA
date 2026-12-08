# Scale perturbation experiments

The question in **Finding 1 · Sensitivity without Exclusivity** concerns a tokenizer trained on reconstruction. The question in **Finding 2 · Bottleneck Placement Reshapes Action Allocation** concerns three tokenizers trained with different constrained scales. In both cases, perturb one scale of one frame pair before quantization. Keep the contributions from all other scales fixed, including later scales.

## Run a sweep

From the repository root, supply a compatible checkpoint and the Before and After RGB frames.

```bash
python -m experiments.findings.scale_noise_sweep \
  --checkpoint "$CHECKPOINT" --images "$BEFORE" "$AFTER" \
  --trained-scale S1 --device cpu --output-dir runs/finding2-s1
```

`--trained-scale` records how the checkpoint was trained. For Finding 1, use `none` with a reconstruction-trained checkpoint. To use the four displayed stages, pass `--noise-percent 0 33 66 100`. For Finding 2, run the default sweep on each of the S1-, S2- and S3-constrained checkpoints, using separate output directories and the same pair and seed. Each sweep gives 63 predictions across three test scales and 21 noise levels. Three trained checkpoints give 189 predictions.

## Read an output

- `before.png` and `after.png` are the inputs. `clean.png` is the unperturbed reconstruction.
- `frames/S2-040.png` is the model prediction when injecting 40% noise into the S2 pre-quantization features. Every scale has a separate zero-noise prediction.
- `manifest.json` records checkpoint and input hashes, model architecture, seed, training constraint, the test scale of each prediction, changed ID count, and its similarity to Before and After. The scope is one frame pair and one noise seed.

For a given test scale, draw Gaussian noise once using the standard deviation of that scale's clean input. Mix the same draw into the input at every requested noise level. The zero-noise case uses the clean inputs exactly. SSIM uses RGB clipped to [0, 1] and an 11 × 11 Gaussian window. MSE and PSNR use the raw predictions.

The project page presents the recorded examples and separate paper statistics. [Findings](https://weiyu0726.github.io/midivla/#finding-two)
