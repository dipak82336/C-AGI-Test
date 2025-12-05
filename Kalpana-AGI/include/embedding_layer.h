#ifndef EMBEDDING_LAYER_H
#define EMBEDDING_LAYER_H

#include "matrix.h"
#include <vector>
#include <fstream>

class EmbeddingLayer {
private:
    Matrix embeddings;
    Matrix pos_embeddings;
    Matrix grad_embeddings;
    Matrix grad_pos_embeddings;
    
    // Adam State
    Matrix m_emb, v_emb;
    Matrix m_pos, v_pos;
    int t;
    
    std::vector<int> last_input;
    
    int vocab_size;
    int embed_dim;
    int max_seq_len;

public:
    EmbeddingLayer(int vocab_size, int embed_dim, int max_seq_len);
    
    Matrix forward(const std::vector<int>& input_indices);
    void backward(const Matrix& grad_output);
    void update_weights(double learning_rate, double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8);
    
    // Persistence
    void save(std::ofstream& file) const;
    void load(std::ifstream& file);
};

#endif // EMBEDDING_LAYER_H
