#ifndef FLATTEN_LAYER_H
#define FLATTEN_LAYER_H

#include "matrix.h"

class FlattenLayer {
public:
    Matrix forward(const Matrix& input) {
        // Just reshape to (1, rows * cols)
        Matrix output = input;
        output.rows = 1;
        output.cols = input.rows * input.cols;
        return output;
    }
    
    Matrix backward(const Matrix& grad_output, int original_rows, int original_cols) {
        // Reshape back to (rows, cols)
        Matrix grad_input = grad_output;
        grad_input.rows = original_rows;
        grad_input.cols = original_cols;
        return grad_input;
    }
};

#endif // FLATTEN_LAYER_H
