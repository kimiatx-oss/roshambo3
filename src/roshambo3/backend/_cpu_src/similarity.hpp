// Which similarity a reported score is, as three coefficients rather than a
// branch. The Python definition is `roshambo3.similarity`; this is the only
// copy of the algebra on the CPU side.
//
//     den = wa*A + wb*B + wc*C          ratio = (den > 0) ? C/den : 0
//
// with A the QUERY self-overlap and B the LIBRARY one. Tanimoto is
// (1, 1, -1); Tversky of query weight X is (X, 1-X, 0).
//
// WHY THE DEFAULT KEEPS A SEPARATE EXPRESSION. `wa*A + wb*B + wc*C` with
// (1,1,-1) is the same value as `A + B - C` in exact arithmetic and is NOT
// reliably the same float32: the general form is three multiplies and two
// adds, which a compiler may contract into FMAs differently from the literal
// two-operation form. NUMERICS_POLICY section 2 makes any such change a
// declared numerics change, and this one buys nothing, so the shipped default
// keeps its literal spelling and the general form is used only where a
// non-default similarity was actually requested. The `tanimoto` flag is that
// switch; it is not an optimization.
#ifndef ROSHAMBO3_CPU_SIMILARITY_HPP
#define ROSHAMBO3_CPU_SIMILARITY_HPP

namespace r3 {
namespace cpu {

struct Similarity {
    float wa = 1.0f;
    float wb = 1.0f;
    float wc = -1.0f;
    //: True for the shipped Tanimoto, which takes the literal expression.
    bool tanimoto = true;
};

//: `C / (wa*A + wb*B + wc*C)`, guarded exactly as the Tanimoto always was.
//
// The guard rule is unchanged and its meaning is similarity-dependent. For the
// Tanimoto, and for a Tversky with both weights strictly positive, a
// non-positive denominator means both sides are empty on this channel and 0 is
// the only honest answer. At X=0 or X=1 one self-overlap drops out of the
// denominator, so `den == 0` can also mean "the side this similarity divides by
// is empty while the other is not" -- still 0, deliberately: an empty query has
// no answer to "what fraction of it is covered", and 0 ranks it last rather
// than first. See roshambo3.similarity.evaluate for the same note.
inline float similarity_ratio(const Similarity& s, float c, float a, float b) {
    const float den = s.tanimoto ? (a + b - c) : (s.wa * a + s.wb * b + s.wc * c);
    return (den > 0.0f) ? (c / den) : 0.0f;
}

//: The float64 form, for the combination scorer, whose ratios and gradient
//: weights are computed in double and stored as float.
//
// DELIBERATELY NOT AN OVERLOAD of `similarity_ratio`. The combo scorer's shape
// overlaps and self-overlaps are all `float`, so an overload set would make the
// float version an exact match and silently compute in float32 what the
// function it replaced -- which took only doubles, and so promoted -- computed
// in double. That is a one-ULP change to a reported score with nothing at the
// call site to show it, which is the kind of thing section 2 of
// NUMERICS_POLICY exists to prevent. Separate names make the precision a
// choice the call site states.
inline double similarity_ratio_f64(const Similarity& s, double c, double a,
                                   double b) {
    const double den = s.tanimoto ? (a + b - c)
                                  : (double(s.wa) * a + double(s.wb) * b +
                                     double(s.wc) * c);
    return den > 0.0 ? c / den : 0.0;
}

//: dT/dC, the weight each channel's raw overlap derivative carries into the
//: mixed descent direction.
//
// For T = C / (wa*A + wb*B + wc*C),
//
//     dT/dC = (wa*A + wb*B) / den^2
//
// which is the Tanimoto's familiar (A + B) / (A + B - C)^2 at (1, 1, -1), and
// collapses to 1/den for any Tversky, whose wc is zero -- a quantity that does
// not move with the pose, so under a Tversky this weight is a per-pair
// constant rather than something the optimizer has to re-evaluate each step.
// Guarded exactly as the ratio is, and for the same reason.
inline double similarity_weight(const Similarity& s, double c, double a,
                                double b) {
    const double wa = s.tanimoto ? 1.0 : double(s.wa);
    const double wb = s.tanimoto ? 1.0 : double(s.wb);
    const double den = s.tanimoto ? (a + b - c)
                                  : (wa * a + wb * b + double(s.wc) * c);
    if (!(den > 0.0)) return 0.0;
    return (wa * a + wb * b) / (den * den);
}

}  // namespace cpu
}  // namespace r3

#endif  // ROSHAMBO3_CPU_SIMILARITY_HPP
