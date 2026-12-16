// The penalty field's Metal kernels (doc/PENALTY_FIELD.md).
//
// UNVERIFIED: written on Linux, never compiled or run on Metal. This file is
// appended to kernels.metal's source ONLY when a context is created with
// `penalty_kernels=True` (backend/metal.py), so a context without a penalty
// compiles exactly the source it always did and cannot be broken by anything
// here. It uses kernels.metal's own helpers (`Grid`, `Params`, `lib`, `rotate`,
// `reduce4`, `tanimoto`, SCALE, PREF) and so must stay appended after it.
//
// Two kernels, mirroring the CPU and CUDA implementations:
//
//   merge_penalty  subtracts mu times the penalty lattice's nodes from the query
//                  field, node by node, in fp32, after `build_field` and before
//                  `pack_field` rounds to a texture. The merged lattice has the
//                  penalty lattice's node positions (metal.py plans it), so a
//                  penalty node lands on exactly one merged node.
//   penalty_post   after the search, evaluates E = sum_j W(x_j) of the penalty
//                  lattice ALONE at each row's reported pose, in software
//                  (trilinear on raw float32 nodes, exactly zero outside the
//                  box), and rewrites the shape columns the penalty changes:
//                  V' = V - mu E (col 3), T' (col 1), col 0 from T', and the
//                  penalty column. Run before the device top-K ingests the rows.
//
// Nodes are float4 [W/PREF, d/du (W/PREF)] in the reduced frame, x-fastest, the
// layout of the query field's own nodes; mu is NOT folded in.

// One penalty lattice. origin_h.xyz is node (0,0,0) in the reduced frame and
// origin_h.w the node spacing; dims_offset.xyz is the NODE count per axis and
// .w the index of its first node in the shared penalty node buffer;
// merged_at.xyz is the index of its origin node inside the merged query
// lattice. Built by metal.py (`query`).
struct PenaltyGrid {
    float4 origin_h;
    uint4 dims_offset;
    uint4 merged_at;
};

struct PenaltyMergeParams {
    float mu;
    uint nq;
};

// Params (kernels.metal) followed by mu: the post pass needs both.
struct PenaltyPostParams {
    Params p;
    float mu;
};

// Trilinear value of the penalty lattice alone at `pos` (reduced frame).
// Exactly zero outside the node box -- a point at or beyond the last node, or
// below the first, contributes nothing -- the same definition the CPU and CUDA
// evaluate (doc/PENALTY_FIELD.md section 3).
float sample_penalty(device const float4* nodes, PenaltyGrid g, float3 pos) {
    float3 t = (pos - g.origin_h.xyz) / g.origin_h.w;
    if (!all(isfinite(t))) return 0.f;
    int3 cell = int3(floor(t));
    int3 cells = int3(g.dims_offset.xyz) - 1;
    if (any(cell < 0) || any(cell >= cells)) return 0.f;
    float3 f = t - float3(cell);
    uint nx = g.dims_offset.x, ny = g.dims_offset.y;
    float acc = 0.f;
    for (uint dz = 0; dz < 2; dz++) {
        float wz = dz ? f.z : 1.f - f.z;
        for (uint dy = 0; dy < 2; dy++) {
            float wy = dy ? f.y : 1.f - f.y;
            for (uint dx = 0; dx < 2; dx++) {
                float w = wz * wy * (dx ? f.x : 1.f - f.x);
                uint idx = g.dims_offset.w +
                           ((uint(cell.z) + dz) * ny + (uint(cell.y) + dy)) * nx +
                           (uint(cell.x) + dx);
                acc += w * nodes[idx].x;
            }
        }
    }
    return acc;
}

// One thread per PENALTY node. `tid` indexes the shared penalty node buffer;
// its row is found by a linear scan, as build_field does for the query field.
kernel void merge_penalty(device const Grid* grids, device float4* field,
                          device const PenaltyGrid* pens,
                          device const float4* nodes,
                          constant PenaltyMergeParams& pp,
                          uint tid [[thread_position_in_grid]]) {
    uint row = 0;
    for (; row < pp.nq; row++) {
        PenaltyGrid pg = pens[row];
        uint size = pg.dims_offset.x * pg.dims_offset.y * pg.dims_offset.z;
        if (tid >= pg.dims_offset.w && tid < pg.dims_offset.w + size) break;
    }
    if (row == pp.nq) return;
    PenaltyGrid pg = pens[row];
    Grid g = grids[row];
    uint k = tid - pg.dims_offset.w;
    uint x = k % pg.dims_offset.x, y = (k / pg.dims_offset.x) % pg.dims_offset.y,
         z = k / (pg.dims_offset.x * pg.dims_offset.y);
    uint mx = x + pg.merged_at.x, my = y + pg.merged_at.y, mz = z + pg.merged_at.z;
    uint dst = g.dims_offset.w +
               (mz * g.dims_offset.y + my) * g.dims_offset.x + mx;
    field[dst] -= pp.mu * nodes[tid];
}

// Four lanes per pair, the optimizer's layout: row = tid / 4, lane = tid % 4,
// each lane striding the library atoms by 4, summed with reduce4.
kernel void penalty_post(device const uint* pq, device const uint* pb,
                         device const uchar* b, device const uchar* counts,
                         device const PenaltyGrid* pens,
                         device const float4* nodes, device float* out,
                         constant PenaltyPostParams& pp,
                         uint tid [[thread_position_in_grid]]) {
    constant Params& p = pp.p;
    uint row = tid / 4, lane = tid % 4;
    if (row >= p.pairs) return;
    device float* o = out + row * R3_N_SCORE_COLUMNS;
    float4 pose = float4(o[9], o[10], o[11], o[12]);
    float3 t = float3(o[13], o[14], o[15]) * SCALE;
    uint qr = pq[row], br = pb[row];
    PenaltyGrid pg = pens[qr];
    float e = 0.f;
    for (uint j = lane; j < counts[br * p.nf]; j += 4) {
        float3 pos = rotate(pose, lib(b, br, j, p), SCALE) + t;
        e += sample_penalty(nodes, pg, pos);
    }
    e = reduce4(e);
    if (lane) return;
    // Reduced overlap units, as write_score computes them: volumes are the
    // reduced sums times PREF.
    float v = o[3] / PREF - pp.mu * e;
    // Through the similarity helper: the penalty is subtracted from the CROSS
    // overlap only, then the reported ratio is whichever similarity was asked
    // for. (The default branch is the Tanimoto expression it always was.)
    float ts = r3_sim_ratio(v, o[5] / PREF, o[6] / PREF,
                            p.sim_wa, p.sim_wb, p.sim_wc);
    o[1] = ts;
    o[3] = v * PREF;
    o[0] = p.color ? (1 - p.mixing) * ts + p.mixing * o[2] : ts;
    o[R3_COL_PENALTY_OVERLAP] = PREF * (pp.mu * e);
}
