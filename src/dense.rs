use crate::quant::{quantize, dequantize};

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
    let mut quant_output: Vec<i32> = vec![0; weights.len()];

    for (i, row) in weights.iter().enumerate() {
        let quant_weights: Vec<i8> = row.iter().map(|&w| quantize(w, weight_scale)).collect();
        let mut sum: i32 = 0;
        for (j, &wq) in quant_weights.iter().enumerate() {
            sum += (wq as i32) * (quant_input[j] as i32);
        }
        let bias_q = quantize(bias[i], output_scale) as i32;
        quant_output[i] = sum + bias_q;
    }

    quant_output
        .iter()
        .map(|&x| dequantize(x as i8, output_scale))
        .collect()
}
