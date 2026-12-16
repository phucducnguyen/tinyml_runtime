mod calibration;
pub mod dense;
pub mod loader;
pub mod model;
pub mod quant;
pub mod relu;

#[cfg(test)]
mod tests {
    use super::dense::dense_layer;

    #[test]
    fn test_dense_layer() {
        let input = vec![1.0, 2.0];
        let weights = vec![vec![0.5, 1.0], vec![1.5, -0.5]];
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
        let expected = [0.0, 0.0, 1.5, 0.0];

        for (o, e) in output.iter().zip(expected.iter()) {
            assert!((o - e).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod model_tests {
    use super::dense::quantized_dense_layer;
    use super::loader::{Layer, RawModel};
    use super::model::SimpleModel;

    fn dense(weights: Vec<Vec<f32>>, bias: Vec<f32>, output_scale: f32) -> Layer {
        Layer::Dense {
            weights,
            bias,
            weight_scale: 0.5,
            output_scale,
        }
    }

    #[test]
    fn sample_model_matches_float_to_one_micro_unit() {
        let raw: RawModel = serde_json::from_str(include_str!("../examples/model.json")).unwrap();
        let output = SimpleModel::new(raw.layers, raw.input_scale).predict(raw.input);
        assert_eq!(output.len(), 1);
        assert!((output[0] - 2.2).abs() < 1e-6);
    }

    #[test]
    fn scale_changes_survive_relu() {
        let model = SimpleModel::new(
            vec![
                dense(vec![vec![1.5], vec![-1.0]], vec![0.0, 0.0], 0.25),
                Layer::Relu,
                dense(vec![vec![1.0, 1.0]], vec![0.0], 0.125),
            ],
            1.0,
        );
        assert_eq!(model.predict(vec![1.0]), [1.5]);
    }

    #[test]
    fn bias_is_added_before_rounding_and_ties_round_away_from_zero() {
        let output = quantized_dense_layer(
            &[0.5],
            &[vec![0.5], vec![-0.5]],
            &[0.25, -0.25],
            0.25,
            0.5,
            1.0,
        );
        assert_eq!(output, [1.0, -1.0]);
    }

    #[test]
    fn signed_clipping_does_not_wrap() {
        let output = quantized_dense_layer(
            &[1000.0],
            &[vec![2.0], vec![-2.0]],
            &[0.0, 0.0],
            1.0,
            1.0,
            1.0,
        );
        assert_eq!(output, [127.0, -128.0]);
    }

    #[test]
    fn dot_product_above_i32_max() {
        let values = vec![-128.0; 131_072];
        let output = quantized_dense_layer(
            &values,
            std::slice::from_ref(&values),
            &[0.0],
            1.0,
            1.0,
            33_554_432.0,
        );
        assert_eq!(output, [2_147_483_648.0]);
    }

    #[test]
    fn invalid_scales_and_nonfinite_data_are_rejected() {
        for value in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(SimpleModel::new(vec![], value).try_predict(&[1.0]).is_err());
            let layer = dense(vec![vec![1.0]], vec![0.0], value);
            assert!(
                SimpleModel::new(vec![layer], 1.0)
                    .try_predict(&[1.0])
                    .is_err()
            );
        }
        assert!(
            SimpleModel::new(vec![], 1.0)
                .try_predict(&[f32::NAN])
                .is_err()
        );
        let bad = dense(vec![vec![f32::INFINITY]], vec![0.0], 1.0);
        assert!(
            SimpleModel::new(vec![bad], 1.0)
                .try_predict(&[1.0])
                .is_err()
        );
    }

    #[test]
    fn rejects_ragged_rows_and_missing_bias_with_layer_index() {
        for bad in [
            dense(vec![vec![1.0], vec![1.0, 2.0]], vec![0.0, 0.0], 1.0),
            dense(vec![vec![1.0]], vec![], 1.0),
        ] {
            let model = SimpleModel::new(vec![Layer::Relu, bad], 1.0);
            assert!(model.try_predict(&[1.0]).unwrap_err().contains("layer 1"));
        }
    }
}
