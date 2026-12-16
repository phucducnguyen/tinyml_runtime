# TinyML Runtime

Run a dense and ReLU network from JSON on a host with Rust 2024 edition support.
The included example compares signed int8 inference against the same network in f32.

```sh
cargo run --locked --bin infer -- examples/model.json
cargo run --locked --example compare
```

Without a path, `infer` reads `examples/model.json` from the current directory.
The comparison example embeds that fixture at build time. It prints

```text
Float reference [2.1999998]
Int8 inference [2.2]
```

## Fit scales from representative inputs

Run the included comparison, then export a calibrated copy of the network.
Use a new output filename. Shell redirection truncates an existing file.

```sh
cargo run --locked --example evaluate
cargo run --locked --bin calibrate -- examples/model.json examples/calibration.json > target/fitted.json
cargo run --locked --bin infer -- target/fitted.json
```

For your own model, supply a JSON array of nonempty input vectors with the same
width as the network. Use finite values with the same preprocessing and typical
range as deployment inputs. Keep evaluation inputs separate. The CLI preserves
the model's embedded input and checks that inference works on it after fitting.
Only the supplied calibration vectors determine the activation ranges.

In Rust, `model.calibrate(&samples)` returns a new model and leaves the original
unchanged. `model.try_predict_float(&input)` computes the unquantized reference.
Calibration replaces the model's input scale and every dense weight and output
scale. Each tensor gets its own largest absolute value divided by 127. Dense
outputs are observed **before ReLU** because the runtime rounds them there.
A zero range uses scale 1. Underflow is guarded with the smallest positive f32.
Rare extremes can reduce precision across the tensor. Values outside the fitted
range can still clip.

### Held-out comparison, 2026-12-15

The [demo](examples/evaluate.rs) fits on the nine combinations of −4, 0 and 4
in [calibration.json](examples/calibration.json). It then compares the fixed
scales in [model.json](examples/model.json) with the fitted ones on a disjoint
16 × 16 grid from −3.75 to 3.75 in steps of 0.5. Each row reports mean absolute
error against the same network's f32 output.

| Synthetic input region | Outputs | Fixed | Calibrated |
| --- | ---: | ---: | ---: |
| Both magnitudes ≤ 2 | 64 | 0.01109 | 0.00979 |
| Either magnitude > 2 | 192 | 0.22753 | 0.00912 |
| Full grid | 256 | 0.17342 | 0.00929 |

Most of the improvement comes from larger inputs. The original example
`[1, 2]` illustrates a cost of covering a wider range. Its output moves from
2.2 to 2.23937 against a float reference of 2.1999998. This synthetic
comparison measures numerical agreement for one model. Task accuracy, energy
and device latency require separate measurements.

### Export the sensor simulation profile

Run the [exporter](examples/sensor_profile.rs) from the repository root. Use a
fresh output path to preserve previous snapshots. The offline command requires
the locked Cargo dependencies to be cached.

```sh
cargo run --offline --locked --quiet --example sensor_profile > target/sensor-profile.json
```

The exporter and `evaluate` share the [same inference pass](examples/held_out/mod.rs).
Schema 1 has a `samples` array with 256 rows. Each row contains `input` as
`[x, y]`, the f32 output `reference`, and the two dequantized int8 outputs
`fixed` and `calibrated`. Both axes increase from −3.75 through 3.75 by
0.5 with y varying fastest. The grid order is arbitrary for scheduling purposes.
It conveys no temporal information.

The embedded inputs come from the synthetic grid above. The exporter uses
[model.json](examples/model.json) and [calibration.json](examples/calibration.json)
at build time and rejects overlap with calibration. Record the Git commit and
output hash with a simulation snapshot. The profile measures numerical
agreement on this host. It supplies no sensor observations, labels, device
costs or timing data. Simulations must specify those assumptions separately.

## Model format and numerical conventions

Start with [examples/model.json](examples/model.json). Supply a nonempty vector
of finite inputs, a positive finite input scale and an ordered list of layers.

- Each dense matrix row produces one output. Its length must match the previous
  layer's width. Supply one real-valued bias per row.
- Each dense layer uses a positive finite weight scale and output scale. The
  latter becomes the input scale of the next dense layer. ReLU preserves scale.
- Quantization divides by the scale, rounds ties away from zero and clips to
  [-128, 127]. Zero maps to zero. The accumulator is a signed 64-bit integer.

For each row, the runtime computes

```text
dot = sum(quantized_input[j] * quantized_weight[j])
real = dot * input_scale * weight_scale + bias
quantized_output = clip(round(real / output_scale), -128, 127)
```

Intermediate activations stay in int8 between dense layers. Final outputs are
multiplied by the last scale. Networks containing only ReLU operate in float.
Use `SimpleModel::try_predict(&input)` for checked inference. The CLI reports
file, parsing or inference errors on stderr with a nonzero exit status. Layer
and row indices start at zero. The original `predict` and low-level functions
assume valid input and can panic if given malformed models.

### Example calibration note, 2026-12-15

A scale of 0.01 caps positive values at 1.27. The original example clipped the
input 2.0, a weight of 1.5 and a hidden activation. It produced 0.0 before the
arithmetic fix and 0.74 with the fix alone. The revised example uses 0.02 for
input and weights, 0.05 for the hidden output and 0.02 for the final output.
These scales cover the values in this example. Choose scales using representative
data for other networks.

## Verification

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo test --locked --release
```

Add `--offline` to Cargo build, run, clippy and test commands when the locked
crates are cached. This host reference implementation uses heap storage and
floating-point scaling, including f64 for requantization. No microcontroller
timing, energy or hardware kernel equivalence has been measured.

### Check a wake threshold between grid points, 2026-12-15

Run `cargo run --locked --example sensor_profile -- --fine` to export the same
network and scales on 4,096 input pairs. These 64 × 64 bin midpoints span
[−4, 4] on each axis and share no coordinates with the original 16 × 16
midpoints or calibration inputs. The default export remains byte-identical.

Using the second input as a cheap wake signal with cutoff 1.5 retained all
52 float scores at or above 1.5 on the original grid. The finer grid rejects
13 of 868 such scores. This illustrates the sensitivity of a threshold test
to sampling resolution. Both grids use the same synthetic network.

### Score a separate batch, 2026-12-15

Build with `cargo build --locked --release --example score_batch`. The example
reads one JSON object from stdin with three arrays. Supply `layers` as in
the model format above, and `calibration` and `evaluation` as separate
arrays of input vectors. It calibrates only on the first partition and
writes a JSON array of scalar int8 inference results in evaluation order.
The caller owns partition selection and normalization. Test with
`cargo test --locked --all-targets`. The Emergence Lab occupancy experiment
uses this interface to evaluate two trained readouts with shared noisy inputs.

### Check Thumb arithmetic without a board, 2026-12-16

Run `python3 virtual_mcu/check.py` from the repository root on Linux. This
optional offline check uses the cached Cargo dependencies, Python 3.8+,
Clang with Arm support, `llvm-nm`, `llvm-size`, `ld.lld` (the Rust toolchain
copy also works), and `qemu-arm-static` or `qemu-arm` with Cortex-M7 support.
Inspect the generated inputs, objects and executable in `target/virtual_mcu/`.

The script runs the Rust calibration CLI and fine sensor profile, then builds
a separate [C port](virtual_mcu/kernel.c) of the fixture's two dense layers
and ReLUs. Only model parameters and input pairs go into the executable.
QEMU user mode runs the Thumb code with the Cortex-M7 CPU model and a
double-precision FPU. A Linux syscall harness returns the final scores for
comparison on the host. With Rust 1.98.1, Clang 23.1.5 and QEMU 11.1.3,
all 8,192 f32 outputs matched bit for bit across both scale settings.

| Clang `-Oz` target | Kernel object `.text` | External helpers | Check |
| --- | ---: | --- | --- |
| Cortex-M0, soft float | 334 bytes | 11 | Compile only |
| Cortex-M4, FPv4-SP | 438 bytes | 9 | Compile only |
| Cortex-M7, FPv5-D16 | 340 bytes | 0 | Execute in QEMU |

Both smaller targets require double-precision software helpers and `round`.
Object sizes exclude those helpers, the model, harness and startup code.
These numbers cannot establish total firmware size or relative speed.
The comparison covers final outputs on this grid only. The Rust runtime
runs on the host. Board startup, peripherals, timing and energy remain
untested.
