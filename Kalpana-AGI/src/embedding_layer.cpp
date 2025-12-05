#include "embedding_layer.h"
#include <random>
#include <cmath>
#include <iostream>
#include <fstream>

EmbeddingLayer::EmbeddingLayer(int vocab_size, int embed_dim, int max_seq_len)
    : vocab_size(vocab_size), embed_dim(embed_dim), max_seq_len(max_seq_len),
      embeddings(vocab_size, embed_dim),
      pos_embeddings(max_seq_len, embed_dim),
      grad_embeddings(vocab_size, embed_dim),
      grad_pos_embeddings(max_seq_len, embed_dim),
      m_emb(vocab_size, embed_dim, 0.0),
      v_emb(vocab_size, embed_dim, 0.0),
      m_pos(max_seq_len, embed_dim, 0.0),
      v_pos(max_seq_len, embed_dim, 0.0),
      t(0)
{
    // Initialize with small random values
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<> d(0.0, 0.1);

    for (int i = 0; i < embeddings.rows; ++i) {
        for (int j = 0; j < embeddings.cols; ++j) {
            embeddings.at(i, j) = d(gen);
        }
    }
    
    for (int i = 0; i < pos_embeddings.rows; ++i) {
        for (int j = 0; j < pos_embeddings.cols; ++j) {
            pos_embeddings.at(i, j) = d(gen);
        }
    }
}

Matrix EmbeddingLayer::forward(const std::vector<int>& input_indices) {
    last_input = input_indices;
    int seq_len = input_indices.size();
    Matrix output(seq_len, embed_dim);
    
    for (int i = 0; i < seq_len; ++i) {
        int token_id = input_indices[i];
        if (token_id < 0 || token_id >= vocab_size) {
            // Handle OOV or padding if necessary, for now just use 0
            token_id = 0; 
        }
        
        for (int j = 0; j < embed_dim; ++j) {
            // Token Embedding + Positional Embedding
            double val = embeddings.at(token_id, j);
            if (i < pos_embeddings.rows) {
                val += pos_embeddings.at(i, j);
            }
            output.at(i, j) = val;
        }
    }
    return output;
}

void EmbeddingLayer::backward(const Matrix& grad_output) {
    int seq_len = last_input.size();
    
    for (int i = 0; i < seq_len; ++i) {
        int token_id = last_input[i];
        if (token_id < 0 || token_id >= vocab_size) token_id = 0;
        
        for (int j = 0; j < embed_dim; ++j) {
            double grad = grad_output.at(i, j);
            
            // Accumulate gradients for token embeddings
            grad_embeddings.at(token_id, j) += grad;
            
            // Accumulate gradients for positional embeddings
            if (i < pos_embeddings.rows) {
                grad_pos_embeddings.at(i, j) += grad;
            }
        }
    }
}

void EmbeddingLayer::update_weights(double learning_rate, double beta1, double beta2, double epsilon) {
    t++;
    double correction1 = 1.0 - std::pow(beta1, t);
    double correction2 = 1.0 - std::pow(beta2, t);

    // Update Token Embeddings
    for (int i = 0; i < embeddings.rows; ++i) {
        for (int j = 0; j < embeddings.cols; ++j) {
            double g = grad_embeddings.at(i, j);
            
            m_emb.at(i, j) = beta1 * m_emb.at(i, j) + (1.0 - beta1) * g;
            v_emb.at(i, j) = beta2 * v_emb.at(i, j) + (1.0 - beta2) * g * g;
            
            double m_hat = m_emb.at(i, j) / correction1;
            double v_hat = v_emb.at(i, j) / correction2;
            
            embeddings.at(i, j) -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
            grad_embeddings.at(i, j) = 0.0; // Reset gradient
        }
    }
    
    // Update Positional Embeddings
    for (int i = 0; i < pos_embeddings.rows; ++i) {
        for (int j = 0; j < pos_embeddings.cols; ++j) {
            double g = grad_pos_embeddings.at(i, j);
            
            m_pos.at(i, j) = beta1 * m_pos.at(i, j) + (1.0 - beta1) * g;
            v_pos.at(i, j) = beta2 * v_pos.at(i, j) + (1.0 - beta2) * g * g;
            
            double m_hat = m_pos.at(i, j) / correction1;
            double v_hat = v_pos.at(i, j) / correction2;
            
            pos_embeddings.at(i, j) -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
            grad_pos_embeddings.at(i, j) = 0.0; // Reset gradient
        }
    }
}

void EmbeddingLayer::save(std::ofstream& file) const {
    file.write((char*)&vocab_size, sizeof(int));
    file.write((char*)&embed_dim, sizeof(int));
    file.write((char*)&max_seq_len, sizeof(int));
    
    for (int i = 0; i < embeddings.rows; ++i) {
        for (int j = 0; j < embeddings.cols; ++j) {
            double val = embeddings.at(i, j);
            file.write((char*)&val, sizeof(double));
        }
    }
    
    for (int i = 0; i < pos_embeddings.rows; ++i) {
        for (int j = 0; j < pos_embeddings.cols; ++j) {
            double val = pos_embeddings.at(i, j);
            file.write((char*)&val, sizeof(double));
        }
    }
}

void EmbeddingLayer::load(std::ifstream& file) {
    file.read((char*)&vocab_size, sizeof(int));
    file.read((char*)&embed_dim, sizeof(int));
    file.read((char*)&max_seq_len, sizeof(int));
    
    embeddings = Matrix(vocab_size, embed_dim);
    pos_embeddings = Matrix(max_seq_len, embed_dim);
    grad_embeddings = Matrix(vocab_size, embed_dim); // Re-init gradients
    grad_pos_embeddings = Matrix(max_seq_len, embed_dim);

    for (int i = 0; i < embeddings.rows; ++i) {
        for (int j = 0; j < embeddings.cols; ++j) {
            double val;
            file.read((char*)&val, sizeof(double));
            embeddings.at(i, j) = val;
        }
    }
    
    for (int i = 0; i < pos_embeddings.rows; ++i) {
        for (int j = 0; j < pos_embeddings.cols; ++j) {
            double val;
            file.read((char*)&val, sizeof(double));
            pos_embeddings.at(i, j) = val;
        }
    }
}
