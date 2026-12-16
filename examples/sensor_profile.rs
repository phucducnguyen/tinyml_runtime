mod held_out;

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let profile = match args.as_slice() {
        [] => held_out::profile()?,
        [flag] if flag == "--fine" => held_out::grid(64)?,
        _ => return Err("usage: sensor_profile [--fine]".into()),
    };
    println!(
        "{}",
        serde_json::to_string(&profile).map_err(|e| e.to_string())?
    );
    Ok(())
}
