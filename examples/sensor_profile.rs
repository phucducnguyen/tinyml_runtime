mod held_out;

fn main() -> Result<(), String> {
    let profile = held_out::profile()?;
    println!(
        "{}",
        serde_json::to_string(&profile).map_err(|e| e.to_string())?
    );
    Ok(())
}
