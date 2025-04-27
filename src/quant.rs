pub fn quantize(x: f32, scale: f32) -> i8 {
    let quantized = (x / scale).round();
    quantized
        .max(i8::MIN as f32)
        .min(i8::MAX as f32) as i8
}

pub fn dequantize(x: i8, scale: f32) -> f32 {
    (x as f32) * scale
}
