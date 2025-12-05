#include "model.h"
#include <fstream>
#include <cmath>
#include <iostream>

void Model::add_layer(std::unique_ptr<DenseLayer> layer) {
    layers.push_back(std::move(layer));
}

Matrix Model::forward(const Matrix& input) {
    Matrix current = input;
    for (auto& layer : layers) {
        current = layer->forward(current);
    }
    last_output = current;
    return current;
}

double Model::compute_loss(const Matrix& output, const Matrix& target) {
    bool is_softmax = false;
    if (!layers.empty() && layers.back()->get_activation() == ActivationType::SOFTMAX) {
        is_softmax = true;
    }

    double loss = 0.0;
    int count = 0;
    
    if (is_softmax) {
        for (int i = 0; i < output.rows; ++i) {
            for (int j = 0; j < output.cols; ++j) {
                if (target.at(i, j) > 0.5) {
                    double val = output.at(i, j);
                    if (val < 1e-9) val = 1e-9;
                    loss -= std::log(val);
                }
            }
            count++;
        }
        return loss / output.rows;
    } else {
        for (int i = 0; i < output.rows; ++i) {
            for (int j = 0; j < output.cols; ++j) {
                double diff = output.at(i, j) - target.at(i, j);
                loss += diff * diff;
                count++;
            }
        }
        return loss / count;
    }
}

double Model::backward(const Matrix& target) {
    double loss = compute_loss(last_output, target);
    
    Matrix grad(last_output.rows, last_output.cols);
    
    bool is_softmax = false;
    if (!layers.empty() && layers.back()->get_activation() == ActivationType::SOFTMAX) {
        is_softmax = true;
    }
    
    if (is_softmax) {
        for (int i = 0; i < last_output.rows; ++i) {
            for (int j = 0; j < last_output.cols; ++j) {
                grad.at(i, j) = last_output.at(i, j) - target.at(i, j);
            }
        }
    } else {
        int n = last_output.rows * last_output.cols;
        for (int i = 0; i < last_output.rows; ++i) {
            for (int j = 0; j < last_output.cols; ++j) {
                grad.at(i, j) = 2.0 * (last_output.at(i, j) - target.at(i, j)) / n;
            }
        }
    }
    
    // Backprop through layers (Accumulate gradients)
    // Note: We don't pass LR here anymore, it's used in update_weights
    for (int i = layers.size() - 1; i >= 0; --i) {
        grad = layers[i]->backward(grad, 0.0); 
    }
    
    last_input_grad = grad; // Store for chaining
    return loss;
}

Matrix Model::get_input_gradient() const {
    return last_input_grad;
}

void Model::update_weights(double learning_rate, double beta1, double beta2, double epsilon) {
    for (auto& layer : layers) {
        layer->update_weights(learning_rate, beta1, beta2, epsilon);
    }
}

int Model::get_total_parameter_count() const {
    int total = 0;
    for (const auto& layer : layers) {
        total += layer->get_parameter_count();
    }
    return total;
}

std::vector<double> Model::get_genome() const {
    std::vector<double> genome;
    for (const auto& layer : layers) {
        auto params = layer->get_parameters();
        genome.insert(genome.end(), params.begin(), params.end());
    }
    return genome;
}

void Model::set_genome(const std::vector<double>& genome) {
    int idx = 0;
    for (auto& layer : layers) {
        int count = layer->get_parameter_count();
        std::vector<double> params(genome.begin() + idx, genome.begin() + idx + count);
        layer->set_parameters(params);
        idx += count;
    }
}

bool Model::save(const std::string& filename) const {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) return false;
    
    auto genome = get_genome();
    int size = genome.size();
    file.write(reinterpret_cast<char*>(&size), sizeof(size));
    file.write(reinterpret_cast<char*>(genome.data()), size * sizeof(double));
    return true;
}

bool Model::load(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) return false;
    
    int size;
    file.read(reinterpret_cast<char*>(&size), sizeof(size));
    std::vector<double> genome(size);
    file.read(reinterpret_cast<char*>(genome.data()), size * sizeof(double));
    
    set_genome(genome);
    return true;
}
