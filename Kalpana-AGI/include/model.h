#ifndef MODEL_H
#define MODEL_H

#include "layer.h"
#include "dense_layer.h"
#include <vector>
#include <memory>
#include <string>

class Model {
private:
    std::vector<std::unique_ptr<DenseLayer>> layers;
    Matrix last_output;
    Matrix last_input_grad;

public:
    void add_layer(std::unique_ptr<DenseLayer> layer);
    
    // Forward pass
    Matrix forward(const Matrix& input);
    
    // Backpropagation (Accumulate gradients)
    double backward(const Matrix& target);
    
    // Get gradient w.r.t input (for chaining models)
    Matrix get_input_gradient() const;
    
    // Update weights (Apply gradients)
    void update_weights(double learning_rate, double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8);
    
    double compute_loss(const Matrix& output, const Matrix& target);
    
    // Serialization
    bool save(const std::string& filename) const;
    bool load(const std::string& filename);
    
    int get_total_parameter_count() const;
    std::vector<double> get_genome() const;
    void set_genome(const std::vector<double>& genome);
};

#endif // MODEL_H
