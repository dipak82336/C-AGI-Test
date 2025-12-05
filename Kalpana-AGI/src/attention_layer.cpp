#include "attention_layer.h"
#include <random>
#include <cmath>
#include <iostream>
#include <fstream>

AttentionLayer::AttentionLayer(int embed_dim)
    : embed_dim(embed_dim), head_dim(embed_dim), // Single head for now
      w_q(embed_dim, embed_dim),
      w_k(embed_dim, embed_dim),
      w_v(embed_dim, embed_dim),
      grad_w_q(embed_dim, embed_dim),
      grad_w_k(embed_dim, embed_dim),
      grad_w_v(embed_dim, embed_dim),
      m_q(embed_dim, embed_dim, 0.0), v_q(embed_dim, embed_dim, 0.0),
      m_k(embed_dim, embed_dim, 0.0), v_k(embed_dim, embed_dim, 0.0),
      m_v(embed_dim, embed_dim, 0.0), v_v(embed_dim, embed_dim, 0.0),
      t(0)
{
    // Xavier Initialization
    std::random_device rd;
    std::mt19937 gen(rd());
    double limit = std::sqrt(6.0 / (embed_dim + embed_dim));
    std::uniform_real_distribution<> d(-limit, limit);

    for (int i = 0; i < embed_dim; ++i) {
        for (int j = 0; j < embed_dim; ++j) {
            w_q.at(i, j) = d(gen);
            w_k.at(i, j) = d(gen);
            w_v.at(i, j) = d(gen);
        }
    }
}

Matrix AttentionLayer::forward(const Matrix& input) {
    last_input = input;
    
    // 1. Linear Projections
    // Input: [SeqLen, EmbedDim]
    // Weights: [EmbedDim, EmbedDim]
    // Output: [SeqLen, EmbedDim]
    // We want Output = Input * Weights^T (standard linear layer)
    // But here weights are [EmbedDim, EmbedDim]. Let's assume W is [In, Out].
    // So Output = Input.dot(W)
    last_q = input.dot(w_q);
    last_k = input.dot(w_k);
    last_v = input.dot(w_v);
    
    // 2. Scaled Dot-Product Attention
    // Scores = Q * K^T / sqrt(d)
    Matrix k_t = last_k.transpose();
    Matrix scores = last_q.dot(k_t);
    double scale = 1.0; // / std::sqrt(head_dim);
    scores = scores.multiply_scalar(scale);
    
    // 3. Softmax
    Matrix::softmax(scores);
    last_scores = scores; // These are the attention weights
    
    // 4. Output = Scores * V
    Matrix output = scores.dot(last_v);
    return output;
}

Matrix AttentionLayer::backward(const Matrix& grad_output) {
    // grad_output: [SeqLen, EmbedDim]
    
    // 4. Backprop through Output = Scores * V
    // dScores = dOutput * V^T
    Matrix v_t = last_v.transpose();
    Matrix grad_scores = grad_output.dot(v_t);
    
    // dV = Scores^T * dOutput
    Matrix scores_t = last_scores.transpose();
    Matrix d_v = scores_t.dot(grad_output);
    
    // 3. Backprop through Softmax
    // Simplified softmax gradient for attention scores
    // dS_i = S_i * (dY_i - sum(S_j * dY_j))
    // This is complex, implementing a simplified version for now:
    // dInputScores = dScores * (Scores * (1 - Scores)) approx
    // Using the Jacobian is expensive.
    // Standard backprop for softmax(x) * v:
    // We already have grad_scores.
    // We need to backprop through softmax to get grad_pre_softmax
    // For each row i:
    // d_pre_softmax_ij = S_ij * (d_scores_ij - sum_k(d_scores_ik * S_ik))
    
    Matrix grad_pre_softmax(grad_scores.rows, grad_scores.cols);
    for (int i = 0; i < grad_scores.rows; ++i) {
        double sum_grad_score_s = 0.0;
        for (int k = 0; k < grad_scores.cols; ++k) {
            sum_grad_score_s += grad_scores.at(i, k) * last_scores.at(i, k);
        }
        for (int j = 0; j < grad_scores.cols; ++j) {
            double s = last_scores.at(i, j);
            grad_pre_softmax.at(i, j) = s * (grad_scores.at(i, j) - sum_grad_score_s);
        }
    }
    
    // 2. Backprop through Scaled Dot Product
    // Pre-Softmax = (Q * K^T) * scale
    // d(Q*K^T) = dPreSoftmax * scale
    double scale = 1.0; // / std::sqrt(head_dim);
    Matrix grad_qt_k = grad_pre_softmax.multiply_scalar(scale);
    
    // dQ = d(Q*K^T) * K
    Matrix grad_q = grad_qt_k.dot(last_k);
    
    // dK^T = Q^T * d(Q*K^T)
    Matrix q_t = last_q.transpose();
    Matrix grad_k_t = q_t.dot(grad_qt_k);
    Matrix grad_k = grad_k_t.transpose();
    
    // 1. Backprop through Linear Projections
    // Y = X * W
    // dX = dY * W^T
    // dW = X^T * dY
    
    // dW_q = Input^T * dQ
    Matrix input_t = last_input.transpose();
    Matrix d_w_q = input_t.dot(grad_q);
    
    // dW_k = Input^T * dK
    Matrix d_w_k = input_t.dot(grad_k);
    
    // dW_v = Input^T * dV
    Matrix d_w_v = input_t.dot(d_v);
    
    // Accumulate gradients
    // Matrix addition is not implemented in Matrix class yet!
    // We need to implement it or do it manually.
    // Let's do it manually for now.
    for(int i=0; i<grad_w_q.rows; ++i) 
        for(int j=0; j<grad_w_q.cols; ++j) 
            grad_w_q.at(i,j) += d_w_q.at(i,j);

    for(int i=0; i<grad_w_k.rows; ++i) 
        for(int j=0; j<grad_w_k.cols; ++j) 
            grad_w_k.at(i,j) += d_w_k.at(i,j);

    for(int i=0; i<grad_w_v.rows; ++i) 
        for(int j=0; j<grad_w_v.cols; ++j) 
            grad_w_v.at(i,j) += d_w_v.at(i,j);
            
    // Compute gradient w.r.t Input
    // dInput = dQ * W_q^T + dK * W_k^T + dV * W_v^T
    Matrix w_q_t = w_q.transpose();
    Matrix w_k_t = w_k.transpose();
    Matrix w_v_t = w_v.transpose();
    
    Matrix d_input_q = grad_q.dot(w_q_t);
    Matrix d_input_k = grad_k.dot(w_k_t);
    Matrix d_input_v = d_v.dot(w_v_t);
    
    Matrix grad_input(last_input.rows, last_input.cols);
    for(int i=0; i<grad_input.rows; ++i) {
        for(int j=0; j<grad_input.cols; ++j) {
            grad_input.at(i,j) = d_input_q.at(i,j) + d_input_k.at(i,j) + d_input_v.at(i,j);
        }
    }
    
    return grad_input;
}

void AttentionLayer::update_weights(double learning_rate, double beta1, double beta2, double epsilon) {
    t++;
    double correction1 = 1.0 - std::pow(beta1, t);
    double correction2 = 1.0 - std::pow(beta2, t);

    auto update_matrix = [&](Matrix& w, Matrix& grad, Matrix& m, Matrix& v) {
        for (int i = 0; i < w.rows; ++i) {
            for (int j = 0; j < w.cols; ++j) {
                double g = grad.at(i, j);
                
                m.at(i, j) = beta1 * m.at(i, j) + (1.0 - beta1) * g;
                v.at(i, j) = beta2 * v.at(i, j) + (1.0 - beta2) * g * g;
                
                double m_hat = m.at(i, j) / correction1;
                double v_hat = v.at(i, j) / correction2;
                
                w.at(i, j) -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
                grad.at(i, j) = 0.0;
            }
        }
    };
    
    update_matrix(w_q, grad_w_q, m_q, v_q);
    update_matrix(w_k, grad_w_k, m_k, v_k);
    update_matrix(w_v, grad_w_v, m_v, v_v);
}

void AttentionLayer::save(std::ofstream& file) const {
    file.write((char*)&embed_dim, sizeof(int));
    file.write((char*)&head_dim, sizeof(int));
    
    auto save_matrix = [&](const Matrix& m) {
        file.write((char*)&m.rows, sizeof(int));
        file.write((char*)&m.cols, sizeof(int));
        for(int i=0; i<m.rows; ++i) {
            for(int j=0; j<m.cols; ++j) {
                double val = m.at(i, j);
                file.write((char*)&val, sizeof(double));
            }
        }
    };
    
    save_matrix(w_q);
    save_matrix(w_k);
    save_matrix(w_v);
}

void AttentionLayer::load(std::ifstream& file) {
    file.read((char*)&embed_dim, sizeof(int));
    file.read((char*)&head_dim, sizeof(int));
    
    // Re-init gradients
    grad_w_q = Matrix(embed_dim, embed_dim);
    grad_w_k = Matrix(embed_dim, embed_dim);
    grad_w_v = Matrix(embed_dim, embed_dim);
    
    auto load_matrix = [&](Matrix& m) {
        int rows, cols;
        file.read((char*)&rows, sizeof(int));
        file.read((char*)&cols, sizeof(int));
        m = Matrix(rows, cols);
        for(int i=0; i<rows; ++i) {
            for(int j=0; j<cols; ++j) {
                double val;
                file.read((char*)&val, sizeof(double));
                m.at(i, j) = val;
            }
        }
    };
    
    load_matrix(w_q);
    load_matrix(w_k);
    load_matrix(w_v);
}
