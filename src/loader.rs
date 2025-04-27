use serde::Deserialize;

#[derive(Deserialize, Debug)]
#[serde(tag = "type")]
pub enum Layer {
    #[serde(rename = "dense")]
    Dense {
        weights: Vec<Vec<f32>>,
        bias: Vec<f32>,
        weight_scale: f32,
        output_scale: f32,
    },
    #[serde(rename = "relu")]
    Relu,
}

#[derive(Deserialize, Debug)]
pub struct RawModel {
    pub input: Vec<f32>,
    pub input_scale: f32,
    pub layers: Vec<Layer>,
}
