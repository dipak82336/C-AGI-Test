#include "matrix.h"
#include <random>
#include <iomanip>

Matrix::Matrix(int r, int c) : rows(r), cols(c) {
    data.resize(r * c, 0.0);
}

Matrix::Matrix(int r, int c, double initial_value) : rows(r), cols(c) {
    data.resize(r * c, initial_value);
}

double& Matrix::at(int r, int c) {
    return data[r * cols + c];
}

const double& Matrix::at(int r, int c) const {
    return data[r * cols + c];
}

Matrix Matrix::add(const Matrix& other) const {
    if (rows != other.rows || cols != other.cols) {
        throw std::invalid_argument("Matrix dimensions must match for addition.");
    }
    Matrix result(rows, cols);
    for (size_t i = 0; i < data.size(); ++i) {
        result.data[i] = data[i] + other.data[i];
    }
    return result;
}

Matrix Matrix::subtract(const Matrix& other) const {
    if (rows != other.rows || cols != other.cols) {
        throw std::invalid_argument("Matrix dimensions must match for subtraction.");
    }
    Matrix result(rows, cols);
    for (size_t i = 0; i < data.size(); ++i) {
        result.data[i] = data[i] - other.data[i];
    }
    return result;
}

Matrix Matrix::multiply_scalar(double scalar) const {
    Matrix result(rows, cols);
    for (size_t i = 0; i < data.size(); ++i) {
        result.data[i] = data[i] * scalar;
    }
    return result;
}

Matrix Matrix::transpose() const {
    Matrix result(cols, rows);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            result.at(j, i) = at(i, j);
        }
    }
    return result;
}

// Optimized Dot Product (Matrix Multiplication)
// Uses IKJ loop order for better cache locality
Matrix Matrix::dot(const Matrix& other) const {
    if (cols != other.rows) {
        throw std::invalid_argument("Matrix dimensions must match for dot product (cols != other.rows).");
    }
    
    Matrix result(rows, other.cols);
    
    for (int i = 0; i < rows; ++i) {
        for (int k = 0; k < cols; ++k) {
            double r_ik = at(i, k); // Cache value from first matrix
            for (int j = 0; j < other.cols; ++j) {
                result.at(i, j) += r_ik * other.at(k, j);
            }
        }
    }
    return result;
}

void Matrix::print() const {
    std::cout << "Matrix (" << rows << "x" << cols << "):" << std::endl;
    for (int i = 0; i < rows; ++i) {
        std::cout << "[ ";
        for (int j = 0; j < cols; ++j) {
            std::cout << std::fixed << std::setprecision(4) << at(i, j) << " ";
        }
        std::cout << "]" << std::endl;
    }
}

Matrix Matrix::random(int r, int c) {
    Matrix result(r, c);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> dis(-1.0, 1.0);
    
    for (auto& val : result.data) {
        val = dis(gen);
    }
    return result;
}

void Matrix::softmax(Matrix& m) {
    for (int i = 0; i < m.rows; ++i) {
        double max_val = -1e9;
        for (int j = 0; j < m.cols; ++j) {
            if (m.at(i, j) > max_val) max_val = m.at(i, j);
        }
        
        double sum = 0.0;
        for (int j = 0; j < m.cols; ++j) {
            m.at(i, j) = std::exp(m.at(i, j) - max_val); // Numerical stability
            sum += m.at(i, j);
        }
        
        for (int j = 0; j < m.cols; ++j) {
            m.at(i, j) /= sum;
        }
    }
}
