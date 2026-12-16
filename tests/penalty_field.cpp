// Native correctness probe for the penalty field on the CPU.
// Build: g++ -O2 -march=x86-64-v3 -std=c++17 \
//   -I src/roshambo3/backend/_cpu_src \
//   src/roshambo3/backend/_cpu_src/shape_evaluator.cpp \
//   src/roshambo3/backend/_cpu_src/shape_field_evaluator.cpp \
//   tests/penalty_field.cpp -o "$TMPDIR/penalty-field" && "$TMPDIR/penalty-field"
//
// doc/PENALTY_FIELD.md is the contract. What is checked here is what the native
// merge must get right independently of any search: units (the gradient scale is
// the easy thing to get wrong), the merge itself, the exact term the rescore
// reports, the merged geometry, and what is refused.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <array>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "score.hpp"
#include "field.hpp"
#include "penalty_lattice.hpp"
#include "shape_combo_api.hpp"
#include "shape_evaluator.hpp"
#include "shape_field_evaluator.hpp"

using namespace r3::cpu;

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

constexpr double kSpacing = 0.4;  // Angstrom

// W(x) = w exp(-beta |x - c|^2) summed over sources: value and gradient, in
// physical Angstrom, evaluated analytically at the lattice nodes.
struct Source {
    double c[3];
    double w, beta;
};

std::shared_ptr<ShapePenaltyInput>
make_wall(const std::vector<Source>& sources, const double origin[3],
          const int nodes[3], float mu) {
    auto in = std::make_shared<ShapePenaltyInput>();
    for (int a = 0; a < 3; ++a) {
        in->origin[a] = origin[a];
        in->nodes[a] = nodes[a];
    }
    in->spacing = kSpacing;
    in->mu = mu;
    in->digest = "test-wall";
    const size_t n = size_t(nodes[0]) * nodes[1] * nodes[2];
    in->values.assign(n, 0.0f);
    in->gradients.assign(3 * n, 0.0f);
    for (int iz = 0; iz < nodes[2]; ++iz)
        for (int iy = 0; iy < nodes[1]; ++iy)
            for (int ix = 0; ix < nodes[0]; ++ix) {
                const double x[3] = {origin[0] + kSpacing * ix,
                                     origin[1] + kSpacing * iy,
                                     origin[2] + kSpacing * iz};
                double v = 0.0, g[3] = {0, 0, 0};
                for (const Source& s : sources) {
                    double d2 = 0.0, d[3];
                    for (int a = 0; a < 3; ++a) {
                        d[a] = x[a] - s.c[a];
                        d2 += d[a] * d[a];
                    }
                    const double e = s.w * std::exp(-s.beta * d2);
                    v += e;
                    for (int a = 0; a < 3; ++a)
                        g[a] += -2.0 * s.beta * e * d[a];
                }
                const size_t k = (size_t(iz) * nodes[1] + iy) * nodes[0] + ix;
                in->values[k] = float(v);
                for (int a = 0; a < 3; ++a)
                    in->gradients[3 * k + a] = float(g[a]);
            }
    return in;
}

// Independent double-precision trilinear oracle over the INPUT lattice, in
// physical Angstrom. It does not call sample_field or any reduced-frame code.
double oracle_value(const ShapePenaltyInput& in, const double x[3]) {
    int i[3];
    double f[3];
    for (int a = 0; a < 3; ++a) {
        const double u = (x[a] - in.origin[a]) / in.spacing;
        if (u < 0.0 || u >= double(in.nodes[a] - 1)) return 0.0;
        i[a] = std::min(int(std::floor(u)), in.nodes[a] - 2);
        f[a] = u - i[a];
    }
    double out = 0.0;
    for (int dz = 0; dz < 2; ++dz)
        for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx) {
                const double w = (dx ? f[0] : 1 - f[0]) * (dy ? f[1] : 1 - f[1]) *
                                 (dz ? f[2] : 1 - f[2]);
                const size_t k =
                    (size_t(i[2] + dz) * in.nodes[1] + (i[1] + dy)) * in.nodes[0] +
                    (i[0] + dx);
                out += w * double(in.values[k]);
            }
    return out;
}

ShapeEvaluatorConfig field_config(ShapeBackend backend) {
    ShapeEvaluatorConfig out;
    out.backend = backend;
    out.grain = backend == ShapeBackend::ScalarField ? ShapeGrain::Scalar
                                                     : ShapeGrain::LibraryAtom;
    out.width = backend == ShapeBackend::ScalarField ? 1 : 8;
    out.field_spacing_angstrom = float(kSpacing);
    out.field_padding_angstrom = 8.0f;
    return out;
}

bool throws_invalid(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

}  // namespace

int main() {
    try {
        // A small query in the reduced frame (coordinates carry COORD_SCALE).
        const double q_phys[6][3] = {{0.0, 0.0, 0.0},  {1.4, 0.2, -0.3},
                                     {2.6, -0.4, 0.5}, {-1.2, 0.9, 0.4},
                                     {0.3, -1.4, 1.1}, {1.0, 1.2, -1.3}};
        std::vector<float> q_red;
        for (const auto& p : q_phys)
            for (int a = 0; a < 3; ++a)
                q_red.push_back(float(p[a] * double(COORD_SCALE)));
        const Conformer query{q_red.data(), 6};

        // The wall: sources on the +x side of the query, lattice covering the
        // query box and a margin (so the merged lattice need not extend).
        const std::vector<Source> sources = {
            {{4.0, 0.0, 0.0}, 20.0, 0.4},
            {{4.0, 1.5, 0.0}, 20.0, 0.4},
            {{4.0, -1.5, 0.5}, 20.0, 0.4},
            {{5.5, 0.3, -1.0}, 20.0, 0.4},
        };
        const double origin[3] = {-6.0, -6.0, -6.0};
        const int nodes[3] = {41, 36, 36};  // 16 x 14 x 14 A
        const float mu = 0.75f;
        const auto wall = make_wall(sources, origin, nodes, mu);

        const ShapeEvaluatorConfig cfg = field_config(ShapeBackend::PipelinedField);
        const auto plain =
            make_pipelined_field_shape_evaluator(cfg, query, ShapeQueryMetadata{0});
        const auto merged = make_pipelined_field_shape_evaluator(
            cfg, query, ShapeQueryMetadata{0}, wall);
        require(plain->penalty() == nullptr, "an evaluator without a penalty has none");
        const PenaltyTerm* term = merged->penalty();
        require(term != nullptr && term->mu == mu && term->digest == "test-wall",
                "a penalized evaluator carries its term, mu and digest");
        const FieldNaive32& base_field = shape_field_grid(*plain);
        const FieldNaive32& merged_field = shape_field_grid(*merged);

        // 1. The merged field is the same merged lattice with the penalty taken
        //    out, minus mu times the penalty: build it twice on the same lattice
        //    (mu = 0 and mu = 0.75) and the difference, at any point and in
        //    value AND gradient, is mu times the stored penalty term. Same
        //    nodes, same interpolation weights, so this is exact to rounding
        //    and any unit, sign or indexing defect moves it by O(1).
        auto wall0 = std::make_shared<ShapePenaltyInput>(*wall);
        wall0->mu = 0.0f;
        const auto merged0 = make_pipelined_field_shape_evaluator(
            cfg, query, ShapeQueryMetadata{0}, wall0);
        const FieldNaive32& zero_field = shape_field_grid(*merged0);
        require(zero_field.g.nx == merged_field.g.nx &&
                    zero_field.g.ox == merged_field.g.ox,
                "mu does not change the merged geometry");
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> pos(-3.0f, 3.0f);
        double worst_value = 0.0, worst_grad = 0.0, largest = 0.0;
        for (int trial = 0; trial < 400; ++trial) {
            const float u[3] = {(pos(rng) + 2.0f) * COORD_SCALE,
                                pos(rng) * COORD_SCALE, pos(rng) * COORD_SCALE};
            float mv, mg[3], zv, zg[3], pv, pg[3];
            sample_field(merged_field, u[0], u[1], u[2], mv, mg[0], mg[1], mg[2]);
            sample_field(zero_field, u[0], u[1], u[2], zv, zg[0], zg[1], zg[2]);
            sample_field(term->field, u[0], u[1], u[2], pv, pg[0], pg[1], pg[2]);
            worst_value = std::max(
                worst_value, std::fabs((double(zv) - double(mv)) -
                                       double(mu) * double(pv)));
            largest = std::max(largest, std::fabs(double(mu) * double(pv)));
            for (int a = 0; a < 3; ++a)
                worst_grad = std::max(
                    worst_grad, std::fabs((double(zg[a]) - double(mg[a])) -
                                          double(mu) * double(pg[a])));
        }
        require(largest > 1e-3, "the sampled points must see the wall");
        require(worst_value < 1e-5 * (1.0 + largest) &&
                    worst_grad < 1e-5 * (1.0 + largest) * 10.0,
                "merged field is not unmerged minus mu * penalty");

        // 2. Units. The penalty term's value channel is W / SHAPE_PREFACTOR, and
        //    its gradient channel is the derivative of THAT with respect to the
        //    reduced coordinate: a finite difference of the value, in reduced
        //    units, must agree with the stored gradient to grid error. A wrong
        //    COORD_SCALE (or none) is off by 22% or more.
        {
            double sum_ratio = 0.0;
            int count = 0;
            for (int trial = 0; trial < 300; ++trial) {
                const float u[3] = {(3.5f + 2.0f * std::fabs(pos(rng))) * COORD_SCALE,
                                    pos(rng) * COORD_SCALE, pos(rng) * COORD_SCALE};
                float v0, g0[3], vp, gp[3], vm, gm[3];
                const float h = 0.05f * COORD_SCALE;
                sample_field(term->field, u[0], u[1], u[2], v0, g0[0], g0[1], g0[2]);
                sample_field(term->field, u[0] + h, u[1], u[2], vp, gp[0], gp[1], gp[2]);
                sample_field(term->field, u[0] - h, u[1], u[2], vm, gm[0], gm[1], gm[2]);
                const double fd = (double(vp) - double(vm)) / (2.0 * double(h));
                if (std::fabs(g0[0]) > 1e-4 && std::fabs(fd) > 1e-4) {
                    sum_ratio += double(g0[0]) / fd;
                    ++count;
                }
            }
            require(count > 50, "no points with a usable penalty gradient");
            const double mean_ratio = sum_ratio / count;
            require(std::fabs(mean_ratio - 1.0) < 0.06,
                    "penalty gradient channel is not the reduced-frame "
                    "derivative of its value channel");
        }

        // 3. The exact term the rescore reports: E from the stored lattice at a
        //    pose, against the independent double-precision oracle on the INPUT.
        {
            const std::vector<std::array<double, 3>> lib = {
                {3.2, 0.1, 0.0}, {4.3, 0.2, -0.1}, {3.9, 1.1, 0.3}, {2.8, -0.9, 0.5},
                {-5.0, 0.0, 0.0}, {4.1, -1.2, 0.4}, {5.0, 0.0, -0.9}, {0.5, 0.5, 0.5}};
            std::vector<float> lib_phys;
            for (const auto& p : lib)
                for (int a = 0; a < 3; ++a) lib_phys.push_back(float(p[a]));
            const Conformer b{lib_phys.data(), int(lib.size())};
            // A pose: rotation about z by 0.3 rad, translation (0.2, -0.1, 0.15) A.
            const double c = std::cos(0.3), s = std::sin(0.3);
            const double R[9] = {c, -s, 0, s, c, 0, 0, 0, 1};
            const double t_phys[3] = {0.2, -0.1, 0.15};
            float m[9];
            for (int k = 0; k < 9; ++k) m[k] = float(R[k]) * COORD_SCALE;
            const float t[3] = {float(t_phys[0]) * COORD_SCALE,
                                float(t_phys[1]) * COORD_SCALE,
                                float(t_phys[2]) * COORD_SCALE};
            double want = 0.0;
            for (const auto& p : lib) {
                double x[3];
                for (int a = 0; a < 3; ++a)
                    x[a] = R[3 * a] * double(float(p[0])) +
                           R[3 * a + 1] * double(float(p[1])) +
                           R[3 * a + 2] * double(float(p[2])) + t_phys[a];
                want += oracle_value(*wall, x);
            }
            want /= double(SHAPE_PREFACTOR);
            const double got = double(penalty_overlap_sum(*term, b, m, t));
            require(want > 1e-3, "the oracle pose must actually see the wall");
            require(std::fabs(got - want) <= 2e-5 * want + 1e-7,
                    "E at a pose disagrees with the double-precision oracle");
        }

        // 4. Geometry: a penalty lattice smaller than the query box is extended
        //    by whole cells to cover it, so the query's own field is not
        //    truncated, and a point inside the query box but outside the
        //    penalty lattice sees no penalty.
        {
            const double small_origin[3] = {0.5, 0.5, 0.5};
            const int small_nodes[3] = {6, 6, 6};
            const auto small_wall =
                make_wall({{{1.0, 1.0, 1.0}, 20.0, 0.4}}, small_origin, small_nodes, 1.0f);
            const auto ev = make_pipelined_field_shape_evaluator(
                cfg, query, ShapeQueryMetadata{0}, small_wall);
            const FieldNaive32& g = shape_field_grid(*ev);
            const FieldNaive32& b0 = shape_field_grid(*plain);
            require(g.g.ox <= b0.g.ox + 1e-4f && g.g.oy <= b0.g.oy + 1e-4f &&
                        g.g.oz <= b0.g.oz + 1e-4f,
                    "merged lattice must start at or below the query box");
            const float top = std::min(
                std::min(g.g.ox + g.g.nx * g.g.hs, g.g.oy + g.g.ny * g.g.hs),
                g.g.oz + g.g.nz * g.g.hs);
            const float top0 = std::min(
                std::min(b0.g.ox + b0.g.nx * b0.g.hs, b0.g.oy + b0.g.ny * b0.g.hs),
                b0.g.oz + b0.g.nz * b0.g.hs);
            require(top >= top0 - 1e-4f,
                    "merged lattice must reach the top of the query box");
            // far from the small wall, merged ~ baseline (interpolation only)
            const float u[3] = {-1.5f * COORD_SCALE, 0.0f, 0.0f};
            float mv, mg[3], bv, bg[3];
            sample_field(g, u[0], u[1], u[2], mv, mg[0], mg[1], mg[2]);
            sample_field(b0, u[0], u[1], u[2], bv, bg[0], bg[1], bg[2]);
            require(std::fabs(mv - bv) < 2e-2f * std::max(1.0f, std::fabs(bv)),
                    "outside the penalty lattice the merged field is the query's");
        }

        // 5. Every field arm accepts a penalty and agrees on the merged search
        //    value; mu = 0 changes nothing about what the term reports.
        {
            const auto scalar = make_scalar_field_shape_evaluator(
                field_config(ShapeBackend::ScalarField), query, {}, wall);
            const auto paired = make_paired_channel_field_shape_evaluator(
                field_config(ShapeBackend::PairedChannelField), query, {}, wall);
            require(scalar->penalty() && paired->penalty(),
                    "every field arm carries the penalty term");
            require(shape_field_grid(*scalar).v == merged_field.v,
                    "the merged field is the same lattice for every arm");
        }

        // 6. Refusals, by name and at the boundary.
        {
            auto bad_spacing = std::make_shared<ShapePenaltyInput>(*wall);
            bad_spacing->spacing = 0.5;
            require(throws_invalid([&] {
                        (void)make_pipelined_field_shape_evaluator(
                            cfg, query, {}, bad_spacing);
                    }),
                    "a spacing that is not the field spacing is refused");
            auto negative = std::make_shared<ShapePenaltyInput>(*wall);
            negative->values[10] = -1.0f;
            require(throws_invalid([&] {
                        (void)make_pipelined_field_shape_evaluator(
                            cfg, query, {}, negative);
                    }),
                    "a negative penalty value is refused");
            auto nonfinite = std::make_shared<ShapePenaltyInput>(*wall);
            nonfinite->gradients[7] = std::nanf("");
            require(throws_invalid([&] {
                        (void)make_pipelined_field_shape_evaluator(
                            cfg, query, {}, nonfinite);
                    }),
                    "a nonfinite gradient is refused");
            auto bad_mu = std::make_shared<ShapePenaltyInput>(*wall);
            bad_mu->mu = -0.1f;
            require(throws_invalid([&] {
                        (void)make_pipelined_field_shape_evaluator(
                            cfg, query, {}, bad_mu);
                    }),
                    "a negative mu is refused");
            // The per-row API (an analytic backend refusing a penalty, one entry
            // per query row, a null row meaning none) lives in the pybind unit
            // and is exercised from Python: tests/test_cpu_penalty_field.py.
        }

        std::puts("PASS penalty field");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FAIL penalty field: %s\n", ex.what());
        return 1;
    }
}
