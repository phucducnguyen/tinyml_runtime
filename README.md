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
