#include "matrix.h"
#include <iostream>
#include <cassert>

void test_addition() {
    std::cout << "Testing Addition..." << std::endl;
    Matrix a(2, 2, 1.0);
    Matrix b(2, 2, 2.0);
    Matrix c = a.add(b);
    
    assert(c.at(0, 0) == 3.0);
    assert(c.at(1, 1) == 3.0);
    std::cout << "Passed!" << std::endl;
}

void test_transpose() {
    std::cout << "Testing Transpose..." << std::endl;
    Matrix a(2, 3);
    a.at(0, 0) = 1; a.at(0, 1) = 2; a.at(0, 2) = 3;
    a.at(1, 0) = 4; a.at(1, 1) = 5; a.at(1, 2) = 6;
    
    Matrix t = a.transpose();
    
    assert(t.rows == 3);
    assert(t.cols == 2);
    assert(t.at(0, 0) == 1);
    assert(t.at(2, 1) == 6);
    std::cout << "Passed!" << std::endl;
}

void test_dot_product() {
    std::cout << "Testing Dot Product..." << std::endl;
    // 2x3 matrix
    Matrix a(2, 3);
    a.at(0, 0) = 1; a.at(0, 1) = 2; a.at(0, 2) = 3;
    a.at(1, 0) = 4; a.at(1, 1) = 5; a.at(1, 2) = 6;
    
    // 3x2 matrix
    Matrix b(3, 2);
    b.at(0, 0) = 7; b.at(0, 1) = 8;
    b.at(1, 0) = 9; b.at(1, 1) = 1;
    b.at(2, 0) = 2; b.at(2, 1) = 3;
    
    // Result should be 2x2
    // [1*7 + 2*9 + 3*2, 1*8 + 2*1 + 3*3] = [7+18+6, 8+2+9] = [31, 19]
    // [4*7 + 5*9 + 6*2, 4*8 + 5*1 + 6*3] = [28+45+12, 32+5+18] = [85, 55]
    
    Matrix c = a.dot(b);
    
    assert(c.rows == 2);
    assert(c.cols == 2);
    assert(c.at(0, 0) == 31);
    assert(c.at(0, 1) == 19);
    assert(c.at(1, 0) == 85);
    assert(c.at(1, 1) == 55);
    std::cout << "Passed!" << std::endl;
}

int main() {
    try {
        test_addition();
        test_transpose();
        test_dot_product();
        std::cout << "All Matrix tests passed successfully!" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Test Failed: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
