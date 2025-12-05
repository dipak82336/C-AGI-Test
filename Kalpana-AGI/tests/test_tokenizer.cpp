#include "tokenizer.h"
#include <iostream>
#include <cassert>

void test_tokenizer() {
    std::cout << "Testing Tokenizer..." << std::endl;
    
    Tokenizer tokenizer;
    // Train with math expressions (our tokenizer is optimized for math)
    std::string training_data = "1 + 2 = 3 4 - 5 = -1 6 * 7 = 42";
    
    // 1. Train
    tokenizer.train(training_data);
    std::cout << "Vocab Size: " << tokenizer.get_vocab_size() << std::endl;
    
    // 2. Encode
    std::string input = "2 + 3";
    std::vector<int> tokens = tokenizer.encode(input);
    
    std::cout << "Encoded '" << input << "': ";
    for (int t : tokens) std::cout << t << " ";
    std::cout << std::endl;
    
    assert(tokens.size() == 3); // "2", "+", "3"
    
    // 3. Decode
    std::string decoded = tokenizer.decode(tokens);
    std::cout << "Decoded: " << decoded << std::endl;
    assert(decoded == "2 + 3");
    
    // 4. Unknown words (numbers not in training)
    std::vector<int> unk_tokens = tokenizer.encode("99");
    assert(unk_tokens[0] == 0); // Should be [UNK]
    
    // 5. Save/Load
    tokenizer.save("vocab.txt");
    
    Tokenizer t2;
    t2.load("vocab.txt");
    assert(t2.get_vocab_size() == tokenizer.get_vocab_size());
    assert(t2.encode("2")[0] == tokenizer.encode("2")[0]);
    
    std::cout << "Passed!" << std::endl;
}

int main() {
    try {
        test_tokenizer();
        std::cout << "All Tokenizer tests passed successfully!" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Test Failed: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
