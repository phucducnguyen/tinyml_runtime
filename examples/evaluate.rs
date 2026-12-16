use tinyml_runtime::{loader::RawModel, model::SimpleModel};

#[derive(Default)]
struct Errors {
    count: usize,
    fixed: f64,
    fitted: f64,
}

fn main() -> Result<(), String> {
    let raw: RawModel =
        serde_json::from_str(include_str!("model.json")).map_err(|e| e.to_string())?;
    let samples: Vec<Vec<f32>> =
        serde_json::from_str(include_str!("calibration.json")).map_err(|e| e.to_string())?;
    let fixed = SimpleModel::new(raw.layers, raw.input_scale);
    let fitted = fixed.calibrate(&samples)?;
    let mut center = Errors::default();
    let mut outer = Errors::default();
    let mut total = Errors::default();
    // Midpoints of half-unit bins on each axis of [-4, 4].
    let axis = |i: usize| i as f32 * 0.5 - 3.75;
    for x in (0..16).map(axis) {
        for y in (0..16).map(axis) {
            let input = [x, y];
            assert!(!samples.iter().any(|s| s == &input));
            let reference = fixed.try_predict_float(&input)?;
            let baseline = fixed.try_predict(&input)?;
            let calibrated = fitted.try_predict(&input)?;
            let group = if x.abs().max(y.abs()) <= 2.0 {
                &mut center
            } else {
                &mut outer
            };
            for stats in [group, &mut total] {
                for ((&target, &a), &b) in reference.iter().zip(&baseline).zip(&calibrated) {
                    stats.count += 1;
                    stats.fixed += f64::from((target - a).abs());
                    stats.fitted += f64::from((target - b).abs());
                }
            }
        }
    }
    println!("Mean absolute error against f32");
    println!("Region  Outputs   Fixed   Calibrated");
    for (name, stats) in [("Center", center), ("Outer", outer), ("All", total)] {
        let n = stats.count as f64;
        println!(
            "{name:<6}  {:>7}  {:>7.5}  {:>10.5}",
            stats.count,
            stats.fixed / n,
            stats.fitted / n
        );
    }
    Ok(())
}
