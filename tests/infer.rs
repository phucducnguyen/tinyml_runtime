use std::process::Command;

#[test]
fn cli_reports_bad_input_without_panicking() {
    let output = Command::new(env!("CARGO_BIN_EXE_infer"))
        .arg("Cargo.toml")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("Cargo.toml"));
    assert!(!stderr.contains("panicked"));
}

#[test]
fn cli_loads_a_model_path() {
    let output = Command::new(env!("CARGO_BIN_EXE_infer"))
        .arg("examples/model.json")
        .output()
        .unwrap();
    assert!(output.status.success());
    assert_eq!(
        String::from_utf8(output.stdout).unwrap().trim(),
        "Model Output: [2.2]"
    );
}
