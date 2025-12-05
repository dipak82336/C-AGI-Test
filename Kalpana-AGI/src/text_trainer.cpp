#include "text_trainer.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <cmath>
#include <random>
#include <algorithm>

NeuralTrainer::NeuralTrainer(int w_size) : window_size(w_size), vocab_size(0) {}

void NeuralTrainer::load_raw_data(const std::vector<std::string>& raw_data) {
    training_inputs.clear();
    training_targets.clear();
    
    std::string combined_text;
    for (const auto& line : raw_data) {
        combined_text += line + " ";
    }
    tokenizer.train(combined_text);
    vocab_size = tokenizer.get_vocab_size();
    
    for (const auto& line : raw_data) {
        std::vector<int> encoded = tokenizer.encode(line);
        if (encoded.size() < 2) continue;
        
        int target = encoded.back();
        std::vector<int> input_seq(encoded.begin(), encoded.end() - 1);
        
        while (input_seq.size() < (size_t)window_size) {
            input_seq.insert(input_seq.begin(), 0);
        }
        if (input_seq.size() > (size_t)window_size) {
            input_seq.erase(input_seq.begin(), input_seq.end() - window_size);
        }
        
        training_inputs.push_back(input_seq);
        training_targets.push_back(target);
    }
    
    std::cout << "Data Loaded. Vocab: " << vocab_size 
              << ", Samples: " << training_inputs.size() << std::endl;
}

void NeuralTrainer::load_vocab(const std::string& filename) {
    if (tokenizer.load(filename)) {
        vocab_size = tokenizer.get_vocab_size();
        std::cout << "Vocab Loaded. Size: " << vocab_size << std::endl;
    }
}

std::vector<int> NeuralTrainer::get_input_indices(const std::vector<int>& sequence) {
    return sequence;
}

Matrix NeuralTrainer::get_target_vector(int target_id) {
    Matrix target(1, vocab_size, 0.0);
    if (target_id >= 0 && target_id < vocab_size) {
        target.at(0, target_id) = 1.0;
    }
    return target;
}

int NeuralTrainer::get_predicted_token(const Matrix& output) {
    int max_idx = 0;
    double max_val = output.at(0, 0);
    for (int i = 1; i < output.cols; ++i) {
        if (output.at(0, i) > max_val) {
            max_val = output.at(0, i);
            max_idx = i;
        }
    }
    return max_idx;
}

// ADAM TRAINING with ATTENTION ARCHITECTURE
void NeuralTrainer::train(int max_epochs, double lr) {
    if (training_inputs.empty()) {
        std::cerr << "No training data!" << std::endl;
        return;
    }

    std::cout << "\n=== ATTENTION ARCHITECTURE TRAINING (Mini-Batch 32) ===" << std::endl;
    std::cout << "Architecture: Embedding(16) -> Attention(16) -> Flatten -> Dense(64) -> Output" << std::endl;
    
    int embed_dim = 128; // Increased to 128
    int hidden_dim = 512; // Increased to 512
    int batch_size = 64; // Increased to 64
    
    // Initialize Components
    embedding_layer = std::make_unique<EmbeddingLayer>(vocab_size, embed_dim, window_size);
    attention_layer = std::make_unique<AttentionLayer>(embed_dim);
    flatten_layer = std::make_unique<FlattenLayer>();
    
    model = std::make_unique<Model>();
    // Input to dense layer is flattened attention output: window_size * embed_dim
    int dense_input_dim = window_size * embed_dim;
    model->add_layer(std::make_unique<DenseLayer>(dense_input_dim, hidden_dim, ActivationType::RELU));
    model->add_layer(std::make_unique<DenseLayer>(hidden_dim, vocab_size, ActivationType::SOFTMAX));
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::vector<size_t> indices(training_inputs.size());
    for (size_t i = 0; i < indices.size(); ++i) indices[i] = i;
    
    double current_lr = lr;
    
    for (int epoch = 0; epoch < max_epochs; ++epoch) {
        std::shuffle(indices.begin(), indices.end(), gen);
        
        double total_loss = 0.0;
        int correct = 0;
        int batch_count = 0;
        
        for (size_t i = 0; i < training_inputs.size(); ++i) {
            size_t idx = indices[i];
            
            // 1. Forward Pass
            Matrix emb_out = embedding_layer->forward(training_inputs[idx]);
            Matrix attn_out = attention_layer->forward(emb_out);
            Matrix flat_out = flatten_layer->forward(attn_out);
            Matrix output = model->forward(flat_out);
            
            Matrix target = get_target_vector(training_targets[idx]);
            if (get_predicted_token(output) == training_targets[idx]) correct++;
            
            // 2. Backward Pass
            double loss = model->backward(target);
            total_loss += loss;
            
            // Backpropagate through new layers
            Matrix grad_dense_input = model->get_input_gradient();
            Matrix grad_flat = flatten_layer->backward(grad_dense_input, window_size, embed_dim);
            Matrix grad_attn = attention_layer->backward(grad_flat);
            embedding_layer->backward(grad_attn);
            
            batch_count++;
            
            if (batch_count >= batch_size) {
                model->update_weights(current_lr);
                attention_layer->update_weights(current_lr);
                embedding_layer->update_weights(current_lr);
                batch_count = 0;
            }
        }
        
        if (batch_count > 0) {
            model->update_weights(current_lr);
            attention_layer->update_weights(current_lr);
            embedding_layer->update_weights(current_lr);
        }
        
        double accuracy = (double)correct / training_inputs.size() * 100;
        
        if (epoch % 10 == 0 || epoch < 10) {
            std::cout << "Epoch " << epoch << " | Loss: " << (total_loss / training_inputs.size())
                      << " | Accuracy: " << accuracy << "%" << std::endl;
        }
        
        if (accuracy >= 99.0) {
            std::cout << "99%+ Accuracy at Epoch " << epoch << "!" << std::endl;
            break;
        }
    }
    
    int correct = 0;
    for (size_t i = 0; i < training_inputs.size(); ++i) {
        Matrix emb_out = embedding_layer->forward(training_inputs[i]);
        Matrix attn_out = attention_layer->forward(emb_out);
        Matrix flat_out = flatten_layer->forward(attn_out);
        Matrix output = model->forward(flat_out);
        if (get_predicted_token(output) == training_targets[i]) correct++;
    }
    double final_acc = (double)correct / training_inputs.size() * 100;
    std::cout << "Final: " << final_acc << "%" << std::endl;
    
    save_model("logic");
}

void NeuralTrainer::save_model(const std::string& prefix) {
    model->save(prefix + "_model.kalpana");
    tokenizer.save(prefix + "_vocab.txt");
    
    std::ofstream file(prefix + "_layers.bin", std::ios::binary);
    if (file.is_open()) {
        embedding_layer->save(file);
        attention_layer->save(file);
        file.close();
    }
    std::cout << "Model saved to " << prefix << "_*" << std::endl;
}

std::string NeuralTrainer::generate(const std::string& seed, int length) {
    if (!model) {
        // Re-construct model for inference
        int embed_dim = 128; // Updated to match training
        int hidden_dim = 512; // Updated to match training
        
        embedding_layer = std::make_unique<EmbeddingLayer>(vocab_size, embed_dim, window_size);
        attention_layer = std::make_unique<AttentionLayer>(embed_dim);
        flatten_layer = std::make_unique<FlattenLayer>();
        
        model = std::make_unique<Model>();
        int dense_input_dim = window_size * embed_dim;
        model->add_layer(std::make_unique<DenseLayer>(dense_input_dim, hidden_dim, ActivationType::RELU));
        model->add_layer(std::make_unique<DenseLayer>(hidden_dim, vocab_size, ActivationType::SOFTMAX));
        
        if (!model->load("logic_model.kalpana")) {
            return "Error: Model not loaded.";
        }
        
        std::ifstream file("logic_layers.bin", std::ios::binary);
        if (file.is_open()) {
            embedding_layer->load(file);
            attention_layer->load(file);
            file.close();
        } else {
            return "Error: Layers not loaded.";
        }
    }
    
    std::string formatted = seed;
    while (!formatted.empty() && std::isspace(formatted.back())) formatted.pop_back();
    if (formatted.find('=') == std::string::npos) {
        formatted += " =";
    }
    
    std::vector<int> window = tokenizer.encode(formatted);
    while (window.size() < (size_t)window_size) window.insert(window.begin(), 0);
    if (window.size() > (size_t)window_size) window.erase(window.begin(), window.end() - window_size);
    
    std::string result = formatted;
    for (int i = 0; i < length; ++i) {
        // Inference
        Matrix emb_out = embedding_layer->forward(window);
        Matrix attn_out = attention_layer->forward(emb_out);
        Matrix flat_out = flatten_layer->forward(attn_out);
        Matrix output = model->forward(flat_out);
        
        int next_token = get_predicted_token(output);
        result += " " + tokenizer.get_word(next_token);
        window.erase(window.begin());
        window.push_back(next_token);
    }
    return result;
}
