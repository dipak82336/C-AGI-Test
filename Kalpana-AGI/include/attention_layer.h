#ifndef ATTENTION_LAYER_H
#define ATTENTION_LAYER_H

#include "matrix.h"
#include <fstream>

class AttentionLayer {
private:
    int embed_dim;
    int head_dim;
    
    Matrix w_q, w_k, w_v;
    Matrix grad_w_q, grad_w_k, grad_w_v;
    
    // Adam State
    Matrix m_q, v_q;
    Matrix m_k, v_k;
    Matrix m_v, v_v;
    int t;
    
    // Cache for backward pass
    Matrix last_input;
    Matrix last_q, last_k, last_v;
    Matrix last_scores;

public:
    AttentionLayer(int embed_dim);
    
    Matrix forward(const Matrix& input);
    Matrix backward(const Matrix& grad_output);
    void update_weights(double learning_rate, double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8);
    
    // Persistence
    void save(std::ofstream& file) const;
    void load(std::ifstream& file);
};

#endif // ATTENTION_LAYER_H
