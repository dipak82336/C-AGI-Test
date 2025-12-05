#include "logic_generator.h"
#include <sstream>
#include <vector>
#include <string>

// Number words - extended for negatives
static std::string get_word(int n) {
    static const std::string words[] = {
        "zero", "one", "two", "three", "four", 
        "five", "six", "seven", "eight", "nine"
    };
    if (n < 0) return "negative " + get_word(-n);
    if (n >= 0 && n <= 9) return words[n];
    return std::to_string(n); // Fallback
}

std::vector<std::string> LogicGenerator::get_all_data(int unused1, int unused2) {
    std::vector<std::string> data;
    
    // Generate ALL possible variations systematically: -9 to 9
    for (int a = -9; a <= 9; ++a) {
        for (int b = -9; b <= 9; ++b) {
            std::string num_a_digit = std::to_string(a);
            std::string num_a_word = get_word(a);
            std::string num_b_digit = std::to_string(b);
            std::string num_b_word = get_word(b);
            
            // Addition
            int sum = a + b;
            data.push_back(num_a_digit + " + " + num_b_digit + " = " + std::to_string(sum));
            data.push_back(num_a_digit + " plus " + num_b_word + " = " + std::to_string(sum));
            data.push_back(num_a_word + " + " + num_b_digit + " = " + std::to_string(sum));
            data.push_back(num_a_word + " plus " + num_b_word + " = " + std::to_string(sum));
            
            // Subtraction
            int diff = a - b;
            data.push_back(num_a_digit + " - " + num_b_digit + " = " + std::to_string(diff));
            data.push_back(num_a_digit + " minus " + num_b_word + " = " + std::to_string(diff));
            data.push_back(num_a_word + " - " + num_b_digit + " = " + std::to_string(diff));
            data.push_back(num_a_word + " minus " + num_b_word + " = " + std::to_string(diff));
            
            // Multiplication
            int prod = a * b;
            data.push_back(num_a_digit + " * " + num_b_digit + " = " + std::to_string(prod));
            data.push_back(num_a_digit + " times " + num_b_word + " = " + std::to_string(prod));
            data.push_back(num_a_word + " * " + num_b_digit + " = " + std::to_string(prod));
            data.push_back(num_a_word + " times " + num_b_word + " = " + std::to_string(prod));
        }
    }
    
    return data;
}
