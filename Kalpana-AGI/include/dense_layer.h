#ifndef DENSE_LAYER_H
#define DENSE_LAYER_H

#include "layer.h"
#include "activation.h"
#include <string>

enum class ActivationType {
    NONE,
    RELU,
    SIGMOID,
    SOFTMAX
};

class DenseLayer : public Layer {
private:
    Matrix weights;
    Matrix biases;
    ActivationType activation;
    
    // Cached values for backpropagation
    Matrix last_input;
    Matrix last_z;
    Matrix last_output;
    
    // Gradient Accumulation
    Matrix grad_w_acc;
    Matrix grad_b_acc;
    
    // Adam Optimizer Cache
    Matrix m_w, v_w;
    Matrix m_b, v_b;
    int t;

public:
    DenseLayer(int input_size, int output_size, ActivationType act = ActivationType::NONE);
    
    Matrix forward(const Matrix& input) override;
    
    // Backprop: Returns gradient for previous layer, accumulates internal gradients
    Matrix backward(const Matrix& grad_output, double learning_rate, double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8);
    
    // Apply accumulated gradients
    void update_weights(double learning_rate, double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8);
    
    // Clear accumulated gradients
    void clear_gradients();
    
    ActivationType get_activation() const { return activation; }
    
    int get_parameter_count() const override;
    std::vector<double> get_parameters() const override;
    void set_parameters(const std::vector<double>& params) override;
};

#endif // DENSE_LAYER_H
