#[path = "../examples/held_out/mod.rs"]
mod held_out;

#[test]
fn exported_samples_cover_the_grid_in_order_and_match_the_benchmark() {
    let export = || serde_json::to_string(&held_out::profile().unwrap()).unwrap();
    let json = export();
    assert_eq!(json, export());
    let profile: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(profile["schema"], 1);
    let samples = profile["samples"].as_array().unwrap();
    assert_eq!(samples.len(), 256);

    let mut fixed = 0.0;
    let mut calibrated = 0.0;
    for (i, sample) in samples.iter().enumerate() {
        let x = (i / 16) as f64 / 2.0 - 3.75;
        let y = (i % 16) as f64 / 2.0 - 3.75;
        assert_eq!(sample["input"], serde_json::json!([x, y]));
        let reference = sample["reference"].as_f64().unwrap();
        // Independently evaluate the two dense layers in examples/model.json.
        let a = (0.5 * x + y + 0.1).max(0.0);
        let b = (1.5 * x - 0.5 * y - 0.1).max(0.0);
        assert!((reference - (a - b).max(0.0)).abs() < 1e-6);
        fixed += (reference - sample["fixed"].as_f64().unwrap()).abs();
        calibrated += (reference - sample["calibrated"].as_f64().unwrap()).abs();
    }
    assert_eq!(format!("{:.5}", fixed / 256.0), "0.17342");
    assert_eq!(format!("{:.5}", calibrated / 256.0), "0.00929");
}

#[test]
fn fine_inputs_are_disjoint_and_expose_missed_alerts() {
    let fine = held_out::grid(64).unwrap();
    assert_eq!(fine.samples.len(), 4096);
    for (i, sample) in fine.samples.iter().enumerate() {
        let axis = |j: usize| (2 * j + 1) as f32 / 16.0 - 4.0;
        assert_eq!(sample.input, [axis(i / 64), axis(i % 64)]);
        assert!(sample.calibrated.is_finite() && sample.fixed.is_finite());
    }
    assert!(
        fine.samples
            .iter()
            .any(|s| s.input[1] < 1.5 && s.reference >= 1.5)
    );
    assert!(held_out::grid(0).is_err());
}
