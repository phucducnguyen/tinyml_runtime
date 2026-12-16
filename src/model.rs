use crate::dense::dense_into;
use crate::loader::Layer;
use crate::quant::{dequantize, quantize};

pub struct SimpleModel {
    pub layers: Vec<Layer>,
    pub input_scale: f32,
}

fn valid_scale(scale: f32) -> bool {
    scale.is_finite() && scale > 0.0
}

impl SimpleModel {
    pub fn new(layers: Vec<Layer>, input_scale: f32) -> Self {
        Self {
            layers,
            input_scale,
        }
    }

    pub(crate) fn validate_input(&self, input: &[f32]) -> Result<(), String> {
        if input.is_empty() || !input.iter().all(|x| x.is_finite()) {
            return Err("expected a nonempty input of finite numbers".into());
        }
        let mut width = input.len();
        for (i, layer) in self.layers.iter().enumerate() {
            if let Layer::Dense { weights, bias, .. } = layer {
                if weights.is_empty() || weights.len() != bias.len() {
                    return Err(format!(
                        "layer {i} needs a nonempty matrix and one bias per row"
                    ));
                }
                for (j, (row, b)) in weights.iter().zip(bias).enumerate() {
                    if row.len() != width {
                        return Err(format!(
                            "layer {i} row {j} has {} weights, expected {}",
                            row.len(),
                            width
                        ));
                    }
                    if !b.is_finite() || !row.iter().all(|x| x.is_finite()) {
                        return Err(format!(
                            "layer {i} row {j} contains nonfinite weights or bias"
                        ));
                    }
                }
                width = weights.len();
            }
        }
        Ok(())
    }

    /// Convenience API for trusted models. Use try_predict for external data.
    pub fn predict(&self, input: Vec<f32>) -> Vec<f32> {
        self.try_predict(&input).expect("invalid inference")
    }

    /// Keep intermediate activations in int8 with their own layer's scale.
    pub fn try_predict(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        if !valid_scale(self.input_scale) {
            return Err("input_scale must be finite and positive".into());
        }
        self.validate_input(input)?;
        if !self.layers.iter().any(|l| matches!(l, Layer::Dense { .. })) {
            return Ok(if self.layers.is_empty() {
                input.to_vec()
            } else {
                crate::relu::relu(input)
            });
        };
        let mut scale = self.input_scale;
        let mut current: Vec<i8> = input.iter().map(|&x| quantize(x, scale)).collect();
        let mut next = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            match layer {
                Layer::Dense {
                    weights,
                    bias,
                    weight_scale,
                    output_scale,
                } => {
                    if !valid_scale(*weight_scale) || !valid_scale(*output_scale) {
                        return Err(format!(
                            "layer {i} requires finite, positive weight_scale and output_scale"
                        ));
                    }
                    dense_into(
                        &current,
                        weights,
                        bias,
                        scale,
                        *weight_scale,
                        *output_scale,
                        &mut next,
                    );
                    std::mem::swap(&mut current, &mut next);
                    scale = *output_scale;
                }
                Layer::Relu => current.iter_mut().for_each(|x| *x = (*x).max(0)),
            }
        }
        let output: Vec<_> = current.into_iter().map(|x| dequantize(x, scale)).collect();
        if !output.iter().all(|x| x.is_finite()) {
            return Err("output exceeds the finite f32 range".into());
        }
        Ok(output)
    }
}
