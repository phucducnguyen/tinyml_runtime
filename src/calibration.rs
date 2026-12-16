use crate::{dense::dense_layer, loader::Layer, model::SimpleModel};

fn peak(values: &[f32]) -> f32 {
    values.iter().map(|x| x.abs()).fold(0.0, f32::max)
}

fn scale(max_abs: f32) -> f32 {
    if max_abs == 0.0 {
        return 1.0;
    }
    // Division of tiny subnormal values can round to zero.
    (max_abs / 127.0).max(f32::from_bits(1))
}

impl SimpleModel {
    /// Evaluate the unquantized weights and biases, ignoring all int8 scales.
    pub fn try_predict_float(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        self.validate_input(input)?;
        self.float_pass(input, |_, _| {})
    }

    // Input width and model layout must be validated before this pass.
    fn float_pass(
        &self,
        input: &[f32],
        mut observe: impl FnMut(usize, &[f32]),
    ) -> Result<Vec<f32>, String> {
        let mut current = input.to_vec();
        for (i, layer) in self.layers.iter().enumerate() {
            match layer {
                Layer::Dense { weights, bias, .. } => {
                    current = dense_layer(&current, weights, bias);
                    if !current.iter().all(|x| x.is_finite()) {
                        return Err(format!("layer {i} produced a nonfinite float output"));
                    }
                    // Inference requantizes before a following ReLU.
                    observe(i, &current);
                }
                Layer::Relu => current.iter_mut().for_each(|x| *x = x.max(0.0)),
            }
        }
        Ok(current)
    }

    /// Return a copy with symmetric per-tensor scales fitted to representative
    /// inputs, dense weights, and float dense outputs before ReLU.
    pub fn calibrate(&self, samples: &[Vec<f32>]) -> Result<Self, String> {
        let first = samples
            .first()
            .ok_or("provide at least one calibration sample")?;
        self.validate_input(first)
            .map_err(|e| format!("sample 0: {e}"))?;
        let mut input_peak = 0.0_f32;
        let mut peaks = vec![0.0_f32; self.layers.len()];
        for (index, sample) in samples.iter().enumerate() {
            if sample.len() != first.len() || !sample.iter().all(|x| x.is_finite()) {
                return Err(format!(
                    "sample {index} must contain {} finite inputs",
                    first.len()
                ));
            }
            input_peak = input_peak.max(peak(sample));
            self.float_pass(sample, |i, output| peaks[i] = peaks[i].max(peak(output)))
                .map_err(|e| format!("sample {index}: {e}"))?;
        }
        let mut layers = self.layers.clone();
        for (layer, output_peak) in layers.iter_mut().zip(peaks) {
            if let Layer::Dense {
                weights,
                weight_scale,
                output_scale,
                ..
            } = layer
            {
                *weight_scale = scale(weights.iter().map(|row| peak(row)).fold(0.0, f32::max));
                *output_scale = scale(output_peak);
            }
        }
        Ok(Self::new(layers, scale(input_peak)))
    }
}
