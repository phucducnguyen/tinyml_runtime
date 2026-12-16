use serde::Serialize;
use tinyml_runtime::{loader::RawModel, model::SimpleModel};

#[derive(Serialize)]
pub struct Profile {
    pub schema: u8,
    pub samples: Vec<Sample>,
}

#[derive(Serialize)]
pub struct Sample {
    pub input: [f32; 2],
    pub reference: f32,
    pub fixed: f32,
    pub calibrated: f32,
}

fn scalar(output: Vec<f32>) -> Result<f32, String> {
    match output.as_slice() {
        [value] if value.is_finite() => Ok(*value),
        _ => Err("the sensor fixture requires one finite output".into()),
    }
}

pub fn profile() -> Result<Profile, String> {
    grid(16)
}

pub fn grid(side: usize) -> Result<Profile, String> {
    if !matches!(side, 16 | 64) {
        return Err("expected 16 or 64 points per axis".into());
    }
    let raw: RawModel =
        serde_json::from_str(include_str!("../model.json")).map_err(|e| e.to_string())?;
    let calibration: Vec<Vec<f32>> =
        serde_json::from_str(include_str!("../calibration.json")).map_err(|e| e.to_string())?;
    let fixed = SimpleModel::new(raw.layers, raw.input_scale);
    let fitted = fixed.calibrate(&calibration)?;
    let mut samples = Vec::with_capacity(side * side);
    // Midpoints of equal-width bins on each axis of [-4, 4].
    let axis = |i: usize| (i as f32 + 0.5) * (8.0 / side as f32) - 4.0;
    for x in (0..side).map(axis) {
        for y in (0..side).map(axis) {
            let input = [x, y];
            if calibration.iter().any(|s| s == &input) {
                return Err(format!("held-out input {input:?} appears in calibration"));
            }
            samples.push(Sample {
                input,
                reference: scalar(fixed.try_predict_float(&input)?)?,
                fixed: scalar(fixed.try_predict(&input)?)?,
                calibrated: scalar(fitted.try_predict(&input)?)?,
            });
        }
    }
    Ok(Profile { schema: 1, samples })
}
