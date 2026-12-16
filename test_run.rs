use tinyml_runtime::{
    dense::dense_layer,
    loader::{Layer, RawModel},
    model::SimpleModel,
    relu::relu,
};

fn main() -> Result<(), String> {
    let raw: RawModel =
        serde_json::from_str(include_str!("examples/model.json")).map_err(|e| e.to_string())?;
    let model = SimpleModel::new(raw.layers, raw.input_scale);
    let quantized = model.try_predict(&raw.input)?;
    let mut reference = raw.input;
    for layer in &model.layers {
        reference = match layer {
            Layer::Dense { weights, bias, .. } => dense_layer(&reference, weights, bias),
            Layer::Relu => relu(&reference),
        };
    }
    println!("Float reference {reference:?}\nInt8 inference {quantized:?}");
    Ok(())
}
