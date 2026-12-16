use std::{env, fs, process::ExitCode};
use tinyml_runtime::{loader::RawModel, model::SimpleModel};

fn load<T: serde::de::DeserializeOwned>(path: &std::ffi::OsStr) -> Result<T, String> {
    fs::read_to_string(path)
        .map_err(|e| e.to_string())
        .and_then(|data| serde_json::from_str(&data).map_err(|e| e.to_string()))
        .map_err(|e| format!("{}: {e}", std::path::Path::new(path).display()))
}

fn run() -> Result<String, String> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [model_path, samples_path] = args.as_slice() else {
        return Err("Usage: calibrate model.json samples.json".into());
    };
    let raw: RawModel = load(model_path)?;
    let samples: Vec<Vec<f32>> = load(samples_path)?;
    let model = SimpleModel::new(raw.layers, raw.input_scale).calibrate(&samples)?;
    // Ensure the embedded inference input remains usable without fitting on it.
    model.try_predict(&raw.input)?;
    serde_json::to_string_pretty(&RawModel {
        input: raw.input,
        input_scale: model.input_scale,
        layers: model.layers,
    })
    .map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    match run() {
        Ok(json) => {
            println!("{json}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
