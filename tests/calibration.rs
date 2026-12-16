use std::process::Command;
use tinyml_runtime::{
    loader::{Layer, RawModel},
    model::SimpleModel,
};

fn dense(weight: f32, bias: f32) -> Layer {
    Layer::Dense {
        weights: vec![vec![weight]],
        bias: vec![bias],
        weight_scale: 0.01,
        output_scale: 0.01,
    }
}

fn scales(layer: &Layer) -> (f32, f32) {
    match layer {
        Layer::Dense {
            weight_scale,
            output_scale,
            ..
        } => (*weight_scale, *output_scale),
        _ => panic!("expected a dense layer"),
    }
}

#[test]
fn captures_negative_peaks_before_relu_and_follows_float_outputs_after_relu() {
    let model = SimpleModel::new(vec![dense(-2.0, 1.0), Layer::Relu, dense(3.0, -2.0)], 0.01);
    let samples = [vec![-1.0], vec![4.0]];
    let fitted = model.calibrate(&samples).unwrap();
    assert_eq!(fitted.input_scale, 4.0 / 127.);
    // Hidden values are 3 and -7, then ReLU gives 3 and 0.
    assert_eq!(scales(&fitted.layers[0]), (2.0 / 127., 7.0 / 127.));
    assert_eq!(scales(&fitted.layers[2]), (3.0 / 127., 7.0 / 127.));
    assert_eq!(model.input_scale, 0.01);
    assert_eq!(scales(&model.layers[0]), (0.01, 0.01));
    assert_eq!(model.try_predict_float(&[3.0]).unwrap(), [-2.0]);
    let output = fitted.try_predict(&[3.0]).unwrap();
    assert!((output[0] + 2.0).abs() < 0.03);
}

#[test]
fn zero_ranges_get_valid_scales_and_tiny_inputs_do_not_underflow_scale() {
    let model = SimpleModel::new(vec![dense(0.0, 0.0)], 0.01);
    let zero = model.calibrate(&[vec![0.0]]).unwrap();
    assert_eq!(zero.input_scale, 1.0);
    assert_eq!(scales(&zero.layers[0]), (1.0, 1.0));
    assert_eq!(zero.try_predict(&[0.0]).unwrap(), [0.0]);
    let tiny = model.calibrate(&[vec![f32::from_bits(1)]]).unwrap();
    assert!(tiny.input_scale > 0.0);
}

#[test]
fn rejects_bad_samples_shape_and_float_overflow() {
    let model = SimpleModel::new(vec![dense(2.0, 0.0), Layer::Relu], 0.01);
    assert!(model.calibrate(&[]).is_err());
    assert!(model.calibrate(&[vec![]]).is_err());
    for bad in [vec![0.0, 1.0], vec![f32::NAN], vec![-f32::MAX]] {
        assert!(
            model
                .calibrate(&[vec![0.0], bad])
                .err()
                .unwrap()
                .contains("sample 1")
        );
    }
    let invalid = SimpleModel::new(vec![dense(1.0, f32::INFINITY)], 0.01);
    assert!(invalid.calibrate(&[vec![0.0]]).is_err());
    assert!(model.try_predict_float(&[1.0, 2.0]).is_err());
}

#[test]
fn cli_exports_loadable_scales_and_preserves_inputs() {
    let output = Command::new(env!("CARGO_BIN_EXE_calibrate"))
        .args(["examples/model.json", "examples/calibration.json"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let raw: RawModel = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(raw.input, [1.0, 2.0]);
    assert_eq!(raw.input_scale, 4.0 / 127.);
    let model = SimpleModel::new(raw.layers, raw.input_scale);
    assert!((model.try_predict_float(&raw.input).unwrap()[0] - 2.2).abs() < 1e-6);
    assert!((model.try_predict(&raw.input).unwrap()[0] - 2.2).abs() < 0.05);
}

#[test]
fn cli_rejects_invalid_calibration_file_without_exporting_partial_json() {
    let output = Command::new(env!("CARGO_BIN_EXE_calibrate"))
        .args(["examples/model.json", "examples/model.json"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("examples/model.json"));
}

#[test]
fn wider_calibration_can_trade_away_resolution_on_small_values() {
    let original = SimpleModel::new(vec![dense(1.0, 0.0)], 0.01);
    let fitted = original.calibrate(&[vec![-10.0], vec![10.0]]).unwrap();
    // Neither probe occurs in calibration. Check both sides of the tradeoff.
    let error = |model: &SimpleModel, x: f32| (model.try_predict(&[x]).unwrap()[0] - x).abs();
    assert!(error(&fitted, 8.0) < error(&original, 8.0));
    assert!(error(&fitted, 0.01) > error(&original, 0.01));
}
