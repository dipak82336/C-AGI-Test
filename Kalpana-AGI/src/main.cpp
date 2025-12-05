#include "model.h"
#include "dense_layer.h"
#include "text_trainer.h"
#include "logic_generator.h"
#include <iostream>
#include <fstream>
#include <string>

void train_math() {
    std::cout << "=== Math Training (Adam Optimizer) ===" << std::endl;
    
    NeuralTrainer trainer(12); // Increased window size to capture full context
    
    // Generate Full Dataset (-9 to 9)
    auto raw_data = LogicGenerator::get_all_data(0, 0);
    trainer.load_raw_data(raw_data);
    
    // Train
    trainer.train(5, 0.005); // Train for 5 epochs (fast & sufficient)
}

void solve_math() {
    std::cout << "=== Neural Math Solver ===" << std::endl;
    
    NeuralTrainer trainer(12);
    trainer.load_vocab("logic_vocab.txt");
    
    std::string line;
    while (true) {
        std::cout << "\nEnter equation (e.g. '2+2', '9*9') or 'exit': ";
        if (!std::getline(std::cin, line)) break;
        if (line == "exit") break;
        if (line.empty()) continue;
        
        std::string result = trainer.generate(line, 1);
        std::cout << "Result: " << result << std::endl;
    }
}

int main() {
    while (true) {
        std::cout << "\n=== KalpanaAGI Neural Engine ===" << std::endl;
        std::cout << "1. Train Math (Backpropagation)" << std::endl;
        std::cout << "2. Solve Math (Neural Network)" << std::endl;
        std::cout << "3. Exit" << std::endl;
        std::cout << "Select: ";
        
        std::string line;
        if (!std::getline(std::cin, line)) break;
        
        if (line == "1") train_math();
        else if (line == "2") solve_math();
        else if (line == "3") break;
    }
    return 0;
}
