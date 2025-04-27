use std::fs;
use tinyml_runtime::loader::RawModel;
use tinyml_runtime::model::SimpleModel;

fn main() {
    let data = fs::read_to_string("examples/model.json").expect("Failed to read model.json");
    let parsed: RawModel = serde_json::from_str(&data).expect("Failed to parse model.json");

    let model = SimpleModel::new(parsed.layers, parsed.input_scale);
    let result = model.predict(parsed.input);

    println!("Model Output: {:?}", result);
}
