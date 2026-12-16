mod held_out;

#[derive(Default)]
struct Errors {
    count: usize,
    fixed: f64,
    fitted: f64,
}

fn main() -> Result<(), String> {
    let mut center = Errors::default();
    let mut outer = Errors::default();
    let mut total = Errors::default();
    for sample in held_out::profile()?.samples {
        let [x, y] = sample.input;
        let group = if x.abs().max(y.abs()) <= 2.0 {
            &mut center
        } else {
            &mut outer
        };
        for stats in [group, &mut total] {
            stats.count += 1;
            stats.fixed += f64::from((sample.reference - sample.fixed).abs());
            stats.fitted += f64::from((sample.reference - sample.calibrated).abs());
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
