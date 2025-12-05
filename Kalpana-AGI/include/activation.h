#ifndef ACTIVATION_H
#define ACTIVATION_H

#include "matrix.h"
#include <cmath>
#include <algorithm>

class Activation {
public:
    static double relu(double x) {
        return x > 0 ? x : 0;
    }

    static double sigmoid(double x) {
        return 1.0 / (1.0 + std::exp(-x));
    }
    
    // Softmax for a matrix (row-wise)
    static void softmax(Matrix& m) {
        for (int i = 0; i < m.rows; ++i) {
            double max_val = m.at(i, 0);
            for (int j = 1; j < m.cols; ++j) {
                if (m.at(i, j) > max_val) max_val = m.at(i, j);
            }
            
            double sum = 0.0;
            for (int j = 0; j < m.cols; ++j) {
                double val = std::exp(m.at(i, j) - max_val); // Stability fix
                m.at(i, j) = val;
                sum += val;
            }
            
            for (int j = 0; j < m.cols; ++j) {
                m.at(i, j) /= sum;
            }
        }
    }
};

#endif // ACTIVATION_H
