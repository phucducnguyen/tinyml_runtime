use crate::dense::{dense_layer, quantized_dense_layer};
use crate::relu::relu;
use crate::loader::Layer;

pub struct SimpleModel {
    pub layers: Vec<Layer>,
    pub input_scale: f32,
}

impl SimpleModel {
    pub fn new(layers: Vec<Layer>, input_scale: f32) -> Self {
        Self { layers, input_scale }
    }

    pub fn predict(&self, mut input: Vec<f32>) -> Vec<f32> {
        let mut current_scale = self.input_scale;

        for layer in &self.layers {
            input = match layer {
                Layer::Dense { weights, bias, weight_scale, output_scale } => {
                    quantized_dense_layer(
                        &input,
                        weights,
                        bias,
                        current_scale,
                        *weight_scale,
                        *output_scale,
                    )
                },
                Layer::Relu => {
                    relu(&input)
                },
            };
        }

        input
    }
}
