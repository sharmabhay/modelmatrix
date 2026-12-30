#include "modelmatrix/vector_ops.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

void test_vector_addition() {
    const std::vector<float> a{1.0f, -2.0f, 3.5f};
    const std::vector<float> b{4.0f, 5.0f, -1.5f};
    const std::vector<float> expected{5.0f, 3.0f, 2.0f};

    std::vector<float> output(a.size());

    modelmatrix::vector_add_cpu(a, b, output);
    if (!modelmatrix::vectors_close(expected, output)) {
        throw std::runtime_error("CPU vector addition produced incorrect results.");
    }
}

void test_invalid_sizes() {
    const std::vector<float> a{1.0f, 2.0f};
    const std::vector<float> b{3.0f};

    std::vector<float> output(a.size());

    try {
        modelmatrix::vector_add_cpu(a, b, output);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Mismatched vector sizes were not rejected.");
}

void test_empty_vectors() {
    std::vector<float> empty;

    try {
        modelmatrix::vector_add_cpu(empty, empty, empty);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Empty vectors were not rejected.");
}

void test_non_finite_values() {
    const std::vector<float> expected{1.0f};
    const std::vector<float> actual{std::numeric_limits<float>::quiet_NaN()};

    if (modelmatrix::vectors_close(expected, actual)) {
        throw std::runtime_error("NaN was incorrectly accepted.");
    }
}

int main() {
    try {
        test_vector_addition();
        test_invalid_sizes();
        test_empty_vectors();
        test_non_finite_values();

        std::cout << "All CPU vector tests passed.\n";

        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';

        return 1;
    }
}
