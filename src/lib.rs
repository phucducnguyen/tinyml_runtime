pub mod dense;
pub mod relu;
pub mod model;
pub mod loader;
pub mod quant;

#[cfg(test)]
mod tests {
    use super::dense::dense_layer;

    #[test]
    fn test_dense_layer() {
        let input = vec![1.0, 2.0];
        let weights = vec![
            vec![0.5, 1.0],
            vec![1.5, -0.5],
        ];
        let bias = vec![0.1, -0.1];

        let output = dense_layer(&input, &weights, &bias);

        assert_eq!(output.len(), 2);
        assert!((output[0] - 2.6).abs() < 1e-6);
        assert!((output[1] - 0.4).abs() < 1e-6);
    }
}

#[cfg(test)]
mod relu_tests {
    use super::relu::relu;

    #[test]
    fn test_relu() {
        let input = vec![-1.0, 0.0, 1.5, -2.3];
        let output = relu(&input);
        let expected = vec![0.0, 0.0, 1.5, 0.0];

        for (o, e) in output.iter().zip(expected.iter()) {
            assert!((o - e).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod model_tests {
    use super::model::SimpleModel;
    use super::loader::Layer;

    #[test]
    fn test_model_forward() {
        let model = SimpleModel::new(vec![
            Layer::Dense {
                weights: vec![
                    vec![0.5, 1.0],
                    vec![1.5, -0.5],
                ],
                bias: vec![0.1, -0.1],
            },
            Layer::Relu,
            Layer::Dense {
                weights: vec![
                    vec![1.0, -1.0],
                ],
                bias: vec![0.0],
            },
            Layer::Relu,
        ]);

        let input = vec![1.0, 2.0];
        let output = model.predict(input);

        assert_eq!(output.len(), 1);
        assert!(output[0] >= 0.0);
    }
}

#[cfg(test)]
mod quant_dense_tests {
    use super::dense::quantized_dense_layer;

    #[test]
    fn test_quantized_dense_layer() {
        let input = vec![1.0, 2.0];
        let weights = vec![
            vec![0.5, 1.0],
            vec![1.5, -0.5],
        ];
        let bias = vec![0.1, -0.1];

        let input_scale = 0.01;
        let weight_scale = 0.01;
        let output_scale = 0.01;

        let output = quantized_dense_layer(&input, &weights, &bias, input_scale, weight_scale, output_scale);

        assert_eq!(output.len(), 2);
        println!("Quantized dense output: {:?}", output);
    }
}
