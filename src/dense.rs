use crate::quant::{dequantize, quantize, round_to_i8};

pub fn dense_layer(input: &[f32], weights: &[Vec<f32>], bias: &[f32]) -> Vec<f32> {
    let mut output = vec![0.0; weights.len()];

    for (i, row) in weights.iter().enumerate() {
        let mut sum = 0.0;
        for (j, w) in row.iter().enumerate() {
            sum += w * input[j];
        }
        output[i] = sum + bias[i];
    }

    output
}

pub fn quantized_dense_layer(
    input: &[f32],
    weights: &[Vec<f32>],
    bias: &[f32],
    input_scale: f32,
    weight_scale: f32,
    output_scale: f32,
) -> Vec<f32> {
    let quant_input: Vec<i8> = input.iter().map(|&x| quantize(x, input_scale)).collect();
    let mut output = Vec::with_capacity(weights.len());
    dense_into(
        &quant_input,
        weights,
        bias,
        input_scale,
        weight_scale,
        output_scale,
        &mut output,
    );
    output
        .into_iter()
        .map(|x| dequantize(x, output_scale))
        .collect()
}

pub(crate) fn dense_into(
    input: &[i8],
    weights: &[Vec<f32>],
    bias: &[f32],
    input_scale: f32,
    weight_scale: f32,
    output_scale: f32,
    output: &mut Vec<i8>,
) {
    assert_eq!(weights.len(), bias.len());
    let product_scale = f64::from(input_scale) * f64::from(weight_scale);
    output.clear();
    for (row, &offset) in weights.iter().zip(bias) {
        assert_eq!(row.len(), input.len());
        let dot: i64 = input
            .iter()
            .zip(row)
            .map(|(&x, &w)| i64::from(x) * i64::from(quantize(w, weight_scale)))
            .sum();
        // Bias is stored in real units. Round only once, after the addition.
        let value = dot as f64 * product_scale + f64::from(offset);
        output.push(round_to_i8(value / f64::from(output_scale)));
    }
}
