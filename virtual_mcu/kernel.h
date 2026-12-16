#include <stdint.h>

// Fixed topology of examples/model.json. Caller supplies finite fixture values
// and positive scales, exactly as serialized by the host test.
struct neuron {
    float weights[2], bias;
};

struct model {
    float input_scale;
    struct neuron hidden[2], output;
    float hidden_weight_scale, hidden_output_scale;
    float output_weight_scale, output_scale;
};

float predict(const struct model *model, const float input[2]);
