#pragma once

#include <span>

// ==========================================
// 1. PUBLIC VECTOR OPERATION INTERFACES
// ==========================================

namespace modelmatrix {
    // Spans reference existing contiguous arrays without taking ownership or copying their contents.
    void validate_vector_sizes(
        std::span<const float> a,
        std::span<const float> b,
        std::span<float> output
    );
    void vector_add_cpu(
        std::span<const float> a,
        std::span<const float> b,
        std::span<float> output
    );
    bool vectors_close(
        std::span<const float> expected,
        std::span<const float> actual,
        float tolerance = 1e-6f
    );
}
