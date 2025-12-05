#include "text_trainer.h"
#include <iostream>
#include <cassert>
#include <vector>
#include <string>
#include <fstream>

void create_dummy_dataset() {
    std::ofstream file("data/integration_test.txt");
    file << "2 + 2 = 4\n";
    file << "two + two = 4\n";
    file << "10 - 5 = 5\n";
    file << "3 * 3 = 9\n";
    file.close();
}

int main() {
    std::cout << "=== Starting Integration Test ===" << std::endl;

    // 1. Setup Data
    create_dummy_dataset();
    std::vector<std::string> raw_data;
    std::ifstream file("data/integration_test.txt");
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty()) raw_data.push_back(line);
    }
    
    // 2. Initialize Trainer
    // Window size 4 to capture enough context
    NeuralTrainer trainer(4);
    trainer.load_raw_data(raw_data);
    
    // 3. Train
    std::cout << "Training..." << std::endl;
    trainer.train(50, 0.01);
    trainer.save_model("test"); // Save to test_* files
    
    // 4. Verify Inference
    std::cout << "Verifying..." << std::endl;
    
    struct TestCase {
        std::string input;
        std::string expected_suffix;
    };
    
    std::vector<TestCase> tests = {
        {"2 + 2", "4"},
        {"two + two", "4"},
        {"10 - 5", "5"},
        {"3 * 3", "9"}
    };
    
    int passed = 0;
    for (const auto& t : tests) {
        std::string result = trainer.generate(t.input, 1);
        std::cout << "Input: '" << t.input << "' -> Output: '" << result << "'";
        
        // Result should end with the expected suffix
        // Note: generate returns "input + generated", so we check the end
        if (result.find(t.expected_suffix) != std::string::npos) {
            std::cout << " [PASS]" << std::endl;
            passed++;
        } else {
            std::cout << " [FAIL] Expected " << t.expected_suffix << std::endl;
        }
    }
    
    if (passed == tests.size()) {
        std::cout << "=== INTEGRATION TEST PASSED ===" << std::endl;
        return 0;
    } else {
        std::cout << "=== INTEGRATION TEST FAILED ===" << std::endl;
        return 1;
    }
}
