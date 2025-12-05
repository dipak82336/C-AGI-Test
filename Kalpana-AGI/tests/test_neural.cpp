#include "model.h"
#include "dense_layer.h"
#include <iostream>
#include <cassert>

void test_forward_pass() {
    std::cout << "Testing Forward Pass..." << std::endl;
    
    Model model;
    // Input: 2, Hidden: 3 (ReLU), Output: 1 (Sigmoid)
    model.add_layer(std::make_unique<DenseLayer>(2, 3, ActivationType::RELU));
    model.add_layer(std::make_unique<DenseLayer>(3, 1, ActivationType::SIGMOID));
    
    Matrix input(1, 2);
    input.at(0, 0) = 0.5;
    input.at(0, 1) = -0.5;
    
    Matrix output = model.forward(input);
    
    assert(output.rows == 1);
    assert(output.cols == 1);
    
    std::cout << "Output: " << output.at(0, 0) << std::endl;
    std::cout << "Passed!" << std::endl;
}

void test_genome_manipulation() {
    std::cout << "Testing Genome Manipulation..." << std::endl;
    
    Model model;
    model.add_layer(std::make_unique<DenseLayer>(2, 2, ActivationType::NONE));
    
    // 2x2 weights + 2 biases = 6 parameters
    int param_count = model.get_total_parameter_count();
    assert(param_count == 6);
    
    std::vector<double> new_genome = {1, 2, 3, 4, 5, 6};
    model.set_genome(new_genome);
    
    std::vector<double> retrieved = model.get_genome();
    for(size_t i=0; i<new_genome.size(); ++i) {
        assert(retrieved[i] == new_genome[i]);
    }
    
    std::cout << "Passed!" << std::endl;
}

int main() {
    try {
        test_forward_pass();
        test_genome_manipulation();
        std::cout << "All Neural tests passed successfully!" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Test Failed: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
