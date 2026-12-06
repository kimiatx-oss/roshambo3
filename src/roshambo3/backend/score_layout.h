// The score row layout: the ONE native definition of its width and columns.
//
// A result row is `R3_N_SCORE_COLUMNS` float32 values. Every native consumer
// (CPU kernels and worker top-K, CUDA kernels and top-K, the Metal kernel
// source assembled by backend/metal.py) takes the width and the column
// positions from here, never from a literal. The Python definition is
// roshambo3/scores.py; tests/test_score_layout.py parses this header and fails
// if the two disagree, in the same way kernel.hpp's other pinned constants are
// checked against numerics.py.
//
// Plain preprocessor macros on purpose: this file is included from C++, from
// CUDA device code, and (its values only) prepended to the Metal source, so it
// uses no language feature beyond `#define`.
//
// Adding a column means editing this file and roshambo3/scores.py together;
// the layout test names exactly what disagrees.
#pragma once

#define R3_N_SCORE_COLUMNS 21

// Scalars.
#define R3_COL_TANIMOTO_COMBINATION 0
#define R3_COL_TANIMOTO_SHAPE 1
#define R3_COL_TANIMOTO_COLOR 2
#define R3_COL_OVERLAP_VOLUME 3
#define R3_COL_OVERLAP_COLOR 4
#define R3_COL_SELF_OVERLAP_QUERY 5
#define R3_COL_SELF_OVERLAP_LIBRARY 6
#define R3_COL_SELF_COLOR_QUERY 7
#define R3_COL_SELF_COLOR_LIBRARY 8

// The pose: first column of each group, and its width.
#define R3_COL_POSE_QUAT 9
#define R3_COL_POSE_TRANSLATION 13
#define R3_COL_START_QUAT 16

// The volume the penalty field subtracted from the shape overlap, mu * E, in
// cubic Angstrom. Exactly 0.0 for a run with no penalty. (doc/PENALTY_FIELD.md)
#define R3_COL_PENALTY_OVERLAP 20
