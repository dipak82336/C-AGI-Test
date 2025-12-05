#ifndef LOGIC_GENERATOR_H
#define LOGIC_GENERATOR_H

#include <string>
#include <vector>

class LogicGenerator {
public:
    static std::vector<std::string> generate_addition(int count, int max_val);
    static std::vector<std::string> generate_subtraction(int count, int max_val);
    static std::vector<std::string> generate_comparison(int count, int max_val);
    static std::vector<std::string> get_all_data(int count_per_type, int max_val);
};

#endif // LOGIC_GENERATOR_H
