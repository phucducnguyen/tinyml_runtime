use std::{env, fs, path::PathBuf, process::ExitCode};
use tinyml_runtime::loader::RawModel;
use tinyml_runtime::model::SimpleModel;

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1);
    let path = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| "examples/model.json".into());
    if args.next().is_some() {
        eprintln!("Usage: infer [model.json]");
        return ExitCode::FAILURE;
    }
    match fs::read_to_string(&path)
        .map_err(|e| e.to_string())
        .and_then(|data| serde_json::from_str::<RawModel>(&data).map_err(|e| e.to_string()))
        .and_then(|raw| SimpleModel::new(raw.layers, raw.input_scale).try_predict(&raw.input))
    {
        Ok(output) => {
            println!("Model Output: {output:?}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{}: {error}", path.display());
            ExitCode::FAILURE
        }
    }
}
