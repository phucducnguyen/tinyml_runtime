pub fn quantize(x: f32, scale: f32) -> i8 {
    round_to_i8(f64::from(x) / f64::from(scale))
}

pub(crate) fn round_to_i8(x: f64) -> i8 {
    x.round().clamp(i8::MIN as f64, i8::MAX as f64) as i8
}

pub fn dequantize(x: i8, scale: f32) -> f32 {
    f32::from(x) * scale
}
