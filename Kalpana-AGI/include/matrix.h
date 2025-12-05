#ifndef MATRIX_H
#define MATRIX_H

#include <vector>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <algorithm>

class Matrix {
public:
    int rows;
    int cols;
    std::vector<double> data;

    // Constructors
    Matrix() : rows(0), cols(0) {}  // Default constructor
    Matrix(int r, int c);
    Matrix(int r, int c, double initial_value);
    
    // Core Operations
    Matrix add(const Matrix& other) const;
    Matrix subtract(const Matrix& other) const;
    Matrix multiply_scalar(double scalar) const;
    Matrix transpose() const;
    Matrix dot(const Matrix& other) const;
    
    // Utility
    void print() const;
    static Matrix random(int r, int c);
    static void softmax(Matrix& m); // Row-wise softmax
    
    // Accessor (optional, for convenience)
    double& at(int r, int c);
    const double& at(int r, int c) const;
};

#endif // MATRIX_H
