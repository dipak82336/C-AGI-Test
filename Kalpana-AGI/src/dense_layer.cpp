#include "dense_layer.h"
#include <random>
#include <cmath>

DenseLayer::DenseLayer(int input_size, int output_size, ActivationType act)
    : weights(input_size, output_size), 
      biases(1, output_size), 
      activation(act),
      grad_w_acc(input_size, output_size, 0.0),
      grad_b_acc(1, output_size, 0.0),
      m_w(input_size, output_size, 0.0),
      v_w(input_size, output_size, 0.0),
      m_b(1, output_size, 0.0),
      v_b(1, output_size, 0.0),
      t(0) {
    
    // He initialization
    std::random_device rd;
    std::mt19937 gen(rd());
    double scale = std::sqrt(2.0 / input_size);
    std::normal_distribution<> dis(0.0, scale);
    
    for (int i = 0; i < input_size; ++i) {
        for (int j = 0; j < output_size; ++j) {
            weights.at(i, j) = dis(gen);
        }
    }
    for (int j = 0; j < output_size; ++j) {
        biases.at(0, j) = 0.0;
    }
}

Matrix DenseLayer::forward(const Matrix& input) {
    last_input = input;
    
    // z = input * weights + biases
    Matrix z = input.dot(weights);
    for (int i = 0; i < z.rows; ++i) {
        for (int j = 0; j < z.cols; ++j) {
            z.at(i, j) += biases.at(0, j);
        }
    }
    last_z = z;
    
    // Apply activation
    Matrix output = z;
    switch (activation) {
        case ActivationType::RELU:
            for (int i = 0; i < output.rows; ++i) {
                for (int j = 0; j < output.cols; ++j) {
                    output.at(i, j) = Activation::relu(output.at(i, j));
                }
            }
            break;
        case ActivationType::SIGMOID:
            for (int i = 0; i < output.rows; ++i) {
                for (int j = 0; j < output.cols; ++j) {
                    output.at(i, j) = Activation::sigmoid(output.at(i, j));
                }
            }
            break;
        case ActivationType::SOFTMAX:
            Activation::softmax(output);
            break;
        default:
            break;
    }
    
    last_output = output;
    return output;
}

void DenseLayer::clear_gradients() {
    for (int i = 0; i < grad_w_acc.rows; ++i) {
        for (int j = 0; j < grad_w_acc.cols; ++j) {
            grad_w_acc.at(i, j) = 0.0;
        }
    }
    for (int j = 0; j < grad_b_acc.cols; ++j) {
        grad_b_acc.at(0, j) = 0.0;
    }
}

Matrix DenseLayer::backward(const Matrix& grad_output, double learning_rate, double beta1, double beta2, double epsilon) {
    // Gradient through activation
    Matrix grad_z(grad_output.rows, grad_output.cols, 0.0);
    
    switch (activation) {
        case ActivationType::RELU:
            for (int i = 0; i < grad_z.rows; ++i) {
                for (int j = 0; j < grad_z.cols; ++j) {
                    grad_z.at(i, j) = (last_z.at(i, j) > 0) ? grad_output.at(i, j) : 0.0;
                }
            }
            break;
        case ActivationType::SIGMOID:
            for (int i = 0; i < grad_z.rows; ++i) {
                for (int j = 0; j < grad_z.cols; ++j) {
                    double sig = last_output.at(i, j);
                    grad_z.at(i, j) = grad_output.at(i, j) * sig * (1.0 - sig);
                }
            }
            break;
        case ActivationType::SOFTMAX:
            grad_z = grad_output;
            break;
        default:
            grad_z = grad_output;
            break;
    }
    
    // Compute gradients
    Matrix input_T = last_input.transpose();
    Matrix grad_w = input_T.dot(grad_z);
    
    Matrix grad_b(1, biases.cols, 0.0);
    for (int j = 0; j < grad_b.cols; ++j) {
        double sum = 0.0;
        for (int i = 0; i < grad_z.rows; ++i) {
            sum += grad_z.at(i, j);
        }
        grad_b.at(0, j) = sum;
    }
    
    // Accumulate gradients (Mini-Batch)
    for (int i = 0; i < grad_w.rows; ++i) {
        for (int j = 0; j < grad_w.cols; ++j) {
            grad_w_acc.at(i, j) += grad_w.at(i, j);
        }
    }
    for (int j = 0; j < grad_b.cols; ++j) {
        grad_b_acc.at(0, j) += grad_b.at(0, j);
    }
    
    // Gradient for previous layer
    Matrix weights_T = weights.transpose();
    Matrix grad_input = grad_z.dot(weights_T);
    
    return grad_input;
}

void DenseLayer::update_weights(double learning_rate, double beta1, double beta2, double epsilon) {
    t++;
    double correction1 = 1.0 - std::pow(beta1, t);
    double correction2 = 1.0 - std::pow(beta2, t);
    
    for (int i = 0; i < weights.rows; ++i) {
        for (int j = 0; j < weights.cols; ++j) {
            double g = grad_w_acc.at(i, j); // Accumulated gradient
            m_w.at(i, j) = beta1 * m_w.at(i, j) + (1.0 - beta1) * g;
            v_w.at(i, j) = beta2 * v_w.at(i, j) + (1.0 - beta2) * g * g;
            
            double m_hat = m_w.at(i, j) / correction1;
            double v_hat = v_w.at(i, j) / correction2;
            
            weights.at(i, j) -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
        }
    }
    
    for (int j = 0; j < biases.cols; ++j) {
        double g = grad_b_acc.at(0, j);
        m_b.at(0, j) = beta1 * m_b.at(0, j) + (1.0 - beta1) * g;
        v_b.at(0, j) = beta2 * v_b.at(0, j) + (1.0 - beta2) * g * g;
        
        double m_hat = m_b.at(0, j) / correction1;
        double v_hat = v_b.at(0, j) / correction2;
        
        biases.at(0, j) -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
    }
    
    // Clear gradients after update
    clear_gradients();
}

int DenseLayer::get_parameter_count() const {
    return weights.rows * weights.cols + biases.cols;
}

std::vector<double> DenseLayer::get_parameters() const {
    std::vector<double> params;
    for (int i = 0; i < weights.rows; ++i) {
        for (int j = 0; j < weights.cols; ++j) {
            params.push_back(weights.at(i, j));
        }
    }
    for (int j = 0; j < biases.cols; ++j) {
        params.push_back(biases.at(0, j));
    }
    return params;
}

void DenseLayer::set_parameters(const std::vector<double>& params) {
    int idx = 0;
    for (int i = 0; i < weights.rows; ++i) {
        for (int j = 0; j < weights.cols; ++j) {
            if (idx < (int)params.size()) weights.at(i, j) = params[idx++];
        }
    }
    for (int j = 0; j < biases.cols; ++j) {
        if (idx < (int)params.size()) biases.at(0, j) = params[idx++];
    }
}
