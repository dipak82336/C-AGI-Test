#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <string>
#include <vector>
#include <map>
#include <unordered_map>

class Tokenizer {
private:
    std::unordered_map<std::string, int> vocab;
    std::unordered_map<int, std::string> reverse_vocab;
    int next_id;

public:
    Tokenizer();
    
    // Core Functions
    void train(const std::string& text);
    std::vector<int> encode(const std::string& text) const;
    std::string decode(const std::vector<int>& tokens) const;
    
    // File I/O
    bool save(const std::string& filename) const;
    bool load(const std::string& filename);
    
    // Utility
    int get_vocab_size() const;
    int get_id(const std::string& word) const; // Returns -1 if not found
    std::string get_word(int id) const;
};

#endif // TOKENIZER_H
