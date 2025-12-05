#ifndef LAYER_H
#define LAYER_H

#include "matrix.h"

class Layer {
public:
    virtual ~Layer() = default;
    virtual Matrix forward(const Matrix& input) = 0;
    
    // For Genetic Algorithm:
    // We need access to weights/biases to mutate them.
    // Since this is a simple library, we can expose them or add mutation methods.
    // For now, let's assume we can get/set parameters.
    
    // Helper to get total parameters (weights + biases)
    virtual int get_parameter_count() const = 0;
    
    // Helper to get/set parameters as a flat vector (for GA)
    virtual std::vector<double> get_parameters() const = 0;
    virtual void set_parameters(const std::vector<double>& params) = 0;
};

#endif // LAYER_H
