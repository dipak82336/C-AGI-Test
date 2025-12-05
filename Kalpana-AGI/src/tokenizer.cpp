#include "tokenizer.h"
#include <sstream>
#include <algorithm>
#include <cctype>
#include <fstream>

Tokenizer::Tokenizer() : next_id(1) {
    vocab["[UNK]"] = 0;
    reverse_vocab[0] = "[UNK]";
}

// Smart Tokenizer: Handles negative numbers and operators
// Auto-inserts spaces around operators: +, -, *, =
// Treats negative numbers (e.g., -9) as single tokens
std::string clean_text(const std::string& text) {
    std::string cleaned;
    for (size_t i = 0; i < text.size(); ++i) {
        char c = text[i];
        if (std::isdigit(c)) {
            cleaned += c;
        } else if (std::isspace(c)) {
            cleaned += ' ';
        } else if (c == '+' || c == '*' || c == '=') {
            // Always pad these with spaces
            cleaned += ' ';
            cleaned += c;
            cleaned += ' ';
        } else if (c == '-') {
            // Minus is tricky: could be operator or negative sign
            // If preceded by digit or space (or start), and followed by digit, it's a negative sign
            bool prev_is_operand = (i == 0) || std::isspace(text[i-1]) || text[i-1] == '=' || text[i-1] == '+' || text[i-1] == '*' || text[i-1] == '-';
            bool next_is_digit = (i + 1 < text.size()) && std::isdigit(text[i+1]);
            
            if (prev_is_operand && next_is_digit) {
                // Negative sign - attach to number
                cleaned += ' ';
                cleaned += '-';
            } else {
                // Subtraction operator
                cleaned += ' ';
                cleaned += '-';
                cleaned += ' ';
            }
        } else if (std::isalpha(c)) {
            cleaned += c;
        } else {
            cleaned += ' ';
        }
    }
    return cleaned;
}

void Tokenizer::train(const std::string& text) {
    std::string cleaned = clean_text(text);
    std::stringstream ss(cleaned);
    std::string word;
    
    while (ss >> word) {
        if (vocab.find(word) == vocab.end()) {
            vocab[word] = next_id;
            reverse_vocab[next_id] = word;
            next_id++;
        }
    }
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    std::string cleaned = clean_text(text);
    std::stringstream ss(cleaned);
    std::string word;
    std::vector<int> encoded;
    
    while (ss >> word) {
        auto it = vocab.find(word);
        if (it != vocab.end()) {
            encoded.push_back(it->second);
        } else {
            encoded.push_back(0); // UNK
        }
    }
    return encoded;
}

std::string Tokenizer::decode(const std::vector<int>& tokens) const {
    std::string result;
    for (int token : tokens) {
        auto it = reverse_vocab.find(token);
        if (it != reverse_vocab.end()) {
            if (!result.empty()) result += " ";
            result += it->second;
        }
    }
    return result;
}

std::string Tokenizer::get_word(int token_id) const {
    auto it = reverse_vocab.find(token_id);
    if (it != reverse_vocab.end()) {
        return it->second;
    }
    return "[UNK]";
}

int Tokenizer::get_vocab_size() const {
    return next_id;
}

bool Tokenizer::save(const std::string& filename) const {
    std::ofstream file(filename);
    if (!file.is_open()) return false;
    
    for (const auto& pair : vocab) {
        file << pair.first << " " << pair.second << "\n";
    }
    return true;
}

bool Tokenizer::load(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) return false;
    
    vocab.clear();
    reverse_vocab.clear();
    next_id = 0;
    
    std::string word;
    int id;
    while (file >> word >> id) {
        vocab[word] = id;
        reverse_vocab[id] = word;
        if (id >= next_id) next_id = id + 1;
    }
    return true;
}
