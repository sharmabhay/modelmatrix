#include "modelmatrix/vector_ops.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace modelmatrix {

    // ==========================================
    // 1. INPUT VALIDATION
    // ==========================================

    void validate_vector_sizes(std::span<const float> a, std::span<const float> b,std::span<float> output) {
        if (a.empty()) {
            throw std::invalid_argument("Input vectors cannot be empty.");
        }
        if (a.size() != b.size() || a.size() != output.size()) {
            throw std::invalid_argument("Input and output vectors must have equal sizes.");
        }
    }


    // ==========================================
    // 2. CPU COMPUTATION
    // ==========================================

    // The caller owns the output memory, allowing this operation to run without creating another vector or allocation.
    void vector_add_cpu(std::span<const float> a, std::span<const float> b, std::span<float> output) {
        validate_vector_sizes(a, b, output);

        for (std::size_t i = 0; i < a.size(); ++i) {
            output[i] = a[i] + b[i];
        }
    }


    // ==========================================
    // 3. NUMERICAL VALIDATION
    // ==========================================

    // Floating-point computations may differ slightly across hardware and implementations, so use a numerical tolerance.
    bool vectors_close(std::span<const float> expected, std::span<const float> actual, float tolerance) {
        if (expected.size() != actual.size()) {
            return false;
        }
        if (!std::isfinite(tolerance) || tolerance < 0.0f) {
            throw std::invalid_argument("Tolerance must be finite and non-negative.");
        }

        for (std::size_t i = 0; i < expected.size(); ++i) {
            if (!std::isfinite(expected[i]) || !std::isfinite(actual[i]) || std::fabs(expected[i] - actual[i]) > tolerance) {
                return false;
            }
        }
        return true;
    }
}
