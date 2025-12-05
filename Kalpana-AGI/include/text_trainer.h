#ifndef TEXT_TRAINER_H
#define TEXT_TRAINER_H

#include "model.h"
#include "tokenizer.h"
#include "embedding_layer.h"
#include "attention_layer.h"
#include "flatten_layer.h"
#include <vector>
#include <string>
#include <memory>

class NeuralTrainer {
private:
    std::unique_ptr<Model> model;
    
    // New Architecture Components
    std::unique_ptr<EmbeddingLayer> embedding_layer;
    std::unique_ptr<AttentionLayer> attention_layer;
    std::unique_ptr<FlattenLayer> flatten_layer;
    
    Tokenizer tokenizer;
    int window_size;
    int vocab_size;
    
    std::vector<std::vector<int>> training_inputs;
    std::vector<int> training_targets;

public:
    NeuralTrainer(int window_size);
    
    void load_raw_data(const std::vector<std::string>& raw_data);
    void load_vocab(const std::string& filename);
    
    // Updated to return indices instead of one-hot
    std::vector<int> get_input_indices(const std::vector<int>& sequence);
    Matrix get_target_vector(int target_id);
    
    int get_predicted_token(const Matrix& output);
    
    void train(int max_epochs, double lr = 0.001);
    void save_model(const std::string& prefix);
    std::string generate(const std::string& seed, int length);
};

#endif // TEXT_TRAINER_H
