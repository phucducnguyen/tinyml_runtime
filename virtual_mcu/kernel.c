#include "kernel.h"

static int8_t quantize(double value, float scale) {
    double x = value / scale;
    if (x >= 127) return 127;
    if (x <= -128) return -128;
    return (int8_t)__builtin_round(x);
}

static int8_t dense_relu(const struct neuron *row, const int8_t input[2],
                         float input_scale, float weight_scale, float output_scale) {
    int64_t dot = 0;
    for (unsigned i = 0; i < 2; ++i)
        dot += (int64_t)input[i] * quantize(row->weights[i], weight_scale);

    // Two i8 products have magnitude at most 32768 in total. Narrowing here
    // avoids a compiler runtime dependency for converting int64 to double.
    double value = (int32_t)dot * ((double)input_scale * weight_scale) + row->bias;
    int8_t result = quantize(value, output_scale);
    return result > 0 ? result : 0;
}

float predict(const struct model *m, const float input[2]) {
    int8_t x[2], hidden[2];
    for (unsigned i = 0; i < 2; ++i)
        x[i] = quantize(input[i], m->input_scale);
    for (unsigned i = 0; i < 2; ++i)
        hidden[i] = dense_relu(&m->hidden[i], x, m->input_scale,
                              m->hidden_weight_scale, m->hidden_output_scale);
    return dense_relu(&m->output, hidden, m->hidden_output_scale,
                      m->output_weight_scale, m->output_scale) * m->output_scale;
}
