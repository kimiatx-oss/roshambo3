// The penalty lattice on the CPU: the input Python hands over, the prepared
// reduced-frame term, and the penalty sum E at a pose.
//
// doc/PENALTY_FIELD.md is the contract. In short, a penalty is a non-negative
// function W(x) of position in the query's prepared frame, on a lattice, and
// scoring subtracts mu * sum_j W(x_j) from the shape overlap of a pose. Two
// things are built from one input lattice:
//
//   * a MERGED query field: the query's own shape field with the penalty
//     subtracted node by node (shape_field_evaluator.cpp,
//     build_penalized_shape_field_grid). The pose search samples this one
//     lattice, so no sampler arm changes.
//   * a PenaltyTerm: the penalty lattice alone, kept so the final exact
//     rescore can report E, because the merged field cannot be separated.
//
// UNITS. The input is physical: W in cubic Angstrom per library atom, its
// gradient in cubic Angstrom per Angstrom, the origin and spacing in Angstrom.
// The field is in the reduced-overlap frame (kernel.hpp, NUMERICS_POLICY
// section 4): coordinates carry COORD_SCALE and a shape overlap is
// SHAPE_PREFACTOR times a reduced sum. So a node stores
//
//     value    W / SHAPE_PREFACTOR                  (reduced overlap units)
//     gradient grad_x W / (SHAPE_PREFACTOR * COORD_SCALE)   (d/du, u = s x)
//
// the same quantities, in the same frame, as the query field's own nodes. mu is
// NOT folded into a PenaltyTerm; it is applied where the term is merged and
// where E is reported, so one prepared lattice serves a sweep of mu.
#pragma once

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "score.hpp"
#include "field.hpp"

namespace r3 {
namespace cpu {

//: One query row's penalty lattice as supplied by the caller. Physical
//: Angstrom, the query's prepared frame, node (ix, iy, iz) at
//: origin + spacing * (ix, iy, iz), arrays node-major [z][y][x] (x fastest).
struct ShapePenaltyInput {
    double origin[3] = {0.0, 0.0, 0.0};
    double spacing = 0.0;
    int nodes[3] = {0, 0, 0};      // nx, ny, nz
    std::vector<float> values;     // [nz][ny][nx]    A^3 per library atom, >= 0
    std::vector<float> gradients;  // [nz][ny][nx][3] A^3 per A
    float mu = 0.0f;
    std::string digest;            // content identity, recorded in stamps
};

//: Refuse an input that is not a valid penalty lattice. Everything the
//: Python type enforces is enforced again here, because this is the boundary
//: native code trusts.
inline void validate_penalty_input(const ShapePenaltyInput& in) {
    if (!(std::isfinite(in.spacing) && in.spacing > 0.0))
        throw std::invalid_argument("penalty lattice spacing must be positive");
    for (int a = 0; a < 3; ++a) {
        if (!std::isfinite(in.origin[a]))
            throw std::invalid_argument("penalty lattice origin must be finite");
        if (in.nodes[a] < 2)
            throw std::invalid_argument(
                "penalty lattice needs at least two nodes per axis");
    }
    if (!(std::isfinite(in.mu) && in.mu >= 0.0f))
        throw std::invalid_argument("penalty mu must be finite and non-negative");
    const size_t n =
        size_t(in.nodes[0]) * size_t(in.nodes[1]) * size_t(in.nodes[2]);
    if (in.values.size() != n || in.gradients.size() != 3 * n)
        throw std::invalid_argument(
            "penalty lattice values/gradients do not match its node counts");
    for (float v : in.values)
        if (!std::isfinite(v) || v < 0.0f)
            throw std::invalid_argument(
                "penalty values must be finite and non-negative");
    for (float g : in.gradients)
        if (!std::isfinite(g))
            throw std::invalid_argument("penalty gradients must be finite");
}

// PenaltyTerm (the penalty lattice alone, in the reduced frame) and
// penalty_overlap_sum (E at a pose) are defined in field.hpp, beside the sampler
// and the optimizers that call them.

}  // namespace cpu
}  // namespace r3
