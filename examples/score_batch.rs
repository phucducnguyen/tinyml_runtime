// Fit scales only on the supplied calibration partition, then score a separate batch.
use serde::Deserialize;
use std::io;
use tinyml_runtime::{loader::Layer, model::SimpleModel};

#[derive(Deserialize)]
struct Batch {
    layers: Vec<Layer>,
    calibration: Vec<Vec<f32>>,
    evaluation: Vec<Vec<f32>>,
}

fn score(batch: Batch) -> Result<Vec<f32>, String> {
    if batch.evaluation.is_empty() {
        return Err("empty evaluation partition".into());
    }
    let fitted = SimpleModel::new(batch.layers, 1.0).calibrate(&batch.calibration)?;
    batch
        .evaluation
        .iter()
        .map(|input| match fitted.try_predict(input)?.as_slice() {
            [value] if value.is_finite() => Ok(*value),
            _ => Err("expected a scalar output".into()),
        })
        .collect()
}

fn main() -> Result<(), String> {
    let batch = serde_json::from_reader(io::stdin().lock()).map_err(|e| e.to_string())?;
    let outputs = score(batch)?;
    serde_json::to_writer(io::stdout().lock(), &outputs).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn batch() -> Batch {
        Batch {
            layers: vec![Layer::Dense {
                weights: vec![vec![1.0]],
                bias: vec![0.0],
                weight_scale: 1.0,
                output_scale: 1.0,
            }],
            calibration: vec![vec![1.0]],
            evaluation: vec![vec![1.0], vec![100.0], vec![0.0]],
        }
    }

    #[test]
    fn test_extremes_do_not_change_calibration() {
        assert_eq!(score(batch()).unwrap(), vec![1.0, 1.0, 0.0]);
    }

    #[test]
    fn rejects_mismatched_widths() {
        let mut bad = batch();
        bad.evaluation.push(vec![0.0, 1.0]);
        assert!(score(bad).is_err());
    }
}
