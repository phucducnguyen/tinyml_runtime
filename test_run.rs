use tinyml_runtime::{loader::RawModel, model::SimpleModel};

fn main() -> Result<(), String> {
    let raw: RawModel =
        serde_json::from_str(include_str!("examples/model.json")).map_err(|e| e.to_string())?;
    let model = SimpleModel::new(raw.layers, raw.input_scale);
    let quantized = model.try_predict(&raw.input)?;
    let reference = model.try_predict_float(&raw.input)?;
    println!("Float reference {reference:?}\nInt8 inference {quantized:?}");
    Ok(())
}
