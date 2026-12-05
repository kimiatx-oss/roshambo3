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

}  // namespace cpu
}  // namespace r3

#endif  // ROSHAMBO3_CPU_SIMILARITY_HPP
