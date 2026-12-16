# The penalty field

Executable half: `src/roshambo3/penalty.py` (the lattice type, producers and the
spec a screen carries), `src/roshambo3/reference/penalty.py` (the float64
oracle) and the tests named in section 9. This document says what a penalty
*means*, independently of any backend; every backend's penalty term is held to it.

A penalty field adds a **repulsive term to the shape channel**: it lowers the
score of a pose in proportion to how much of the library molecule sits where
the field is large. The motivating use is a steric wall, a receptor whose atoms
a ligand must not overlap, but the term does not know about receptors. It
knows a non-negative function of position on a lattice.

```python
from roshambo3.penalty import GaussianWall, PenaltySpec, apply_rigid
from roshambo3.engine import ScreenConfig

wall = GaussianWall(apply_rigid(receptor_xyz, rotation, translation),
                    weights=1.0, beta=0.4, frame=(rotation, translation))
config = ScreenConfig(penalty=PenaltySpec(wall, mu=4.0))
```

## 1. Why not the color matrix

A negative interaction cannot be written in the color matrix, for three
independent reasons (`COLOR_CONTRACT.md` §1–§2):

* pair height enters squared (`p^2 r^-1.5`), so a negative height scores like
  its magnitude;
* type 0 (a normal atom) is never a color feature, so no color plane can
  interact with the atoms that actually clash;
* a signed matrix would make the self-overlap quadratic form indefinite, and the
  Tanimoto denominator would lose its positivity.

A penalty enters only the cross term and never touches `V_AA` or `V_BB`, so
none of those problems arise.

## 2. The definition

For a pose, with library atoms at `x_j` (the pose applied to the library
molecule, `COLOR_CONTRACT.md` §4) and a penalty lattice `W >= 0`:

```
E      = sum_j W(x_j)                         [A^3]
V'_AB  = V_AB - mu * E
T'     = V'_AB / (V_AA + V_BB - V'_AB)        guarded like every Tanimoto
```

(Written for the Tanimoto, the default. Under a Tversky the same `V'_AB` is
divided as `X*V_AA + (1-X)*V_BB`; see "The penalty under a Tversky" below, which
also says which of the statements in this section stop holding.)

* `W` is in cubic Angstrom per library atom. `mu >= 0` is dimensionless; the
  sign of the effect lives in the subtraction, so `W >= 0` is validated and a
  negative node is refused (it would be a reward).
* `V_AA` and `V_BB` are untouched. Because `W >= 0` and `mu >= 0`, the
  denominator `V_AA + V_BB - V'_AB` can only grow relative to the unpenalized
  one, so every existing `den > 0` guard stays valid, `T' <= T`, and
  `-1 < T' <= 1`. `T'` is not a normalized similarity in the way `T` is: a heavy
  penalty drives it negative, and it has no fixed lower bound short of -1.
* `mu = 0`, or no field, is the baseline **exactly**: no merge is built and the
  unpenalized path runs, bit for bit.
* **The lattice is the definition of `W`.** Whatever produced it, the penalty a
  pose receives is the trilinear interpolant of the lattice node values at the
  posed atoms. This is what allows producers that are not sums over atom pairs.
* The penalty is a property of the **shape channel**, so a single large clash on
  a large molecule is penalized relative to the union volume, not to the atom
  count: the same absolute penalty costs a large ligand less Tanimoto than a
  small one. That is a choice of this form (the alternative, subtracting from
  the Tanimoto directly, is unnormalized and size-biased the other way); it is
  stated here because it affects how `mu` should be read.

## 3. The lattice

`PenaltyLattice` holds `W` (`float32 [nz, ny, nx]`) and its gradient
(`float32 [nz, ny, nx, 3]`, `dW/dx, dW/dy, dW/dz`) at the nodes of a regular
lattice, in Angstrom and in the **query's prepared frame**. Node `(ix, iy, iz)`
is at `origin + spacing * (ix, iy, iz)`.

* **Gradients are produced analytically** by the producer and stored beside the
  values; they are never obtained by differencing the lattice. This is the rule
  the query shape field already follows.
* Value and gradient channels are **interpolated independently**, as the shape
  field's are. The interpolated gradient is therefore the derivative of the
  interpolated value only up to a grid error. `reference.penalty
  .value_gradient_mismatch` measures it, and it shrinks with spacing (on the
  synthetic wall in the tests: 16% at 0.8 A, 6% at 0.4 A, 3.5% at 0.2 A, relative
  pose-gradient error).
* **Outside the node box the penalty is exactly zero** on every backend. The
  box is half open: a point on the last node plane is outside (every backend
  classifies a point by the cell it falls in, in float32, so a point within
  rounding of a node plane can land on either side; a tapered edge, which is
  zero, makes that immaterial). A
  lattice that is nonzero at its edge makes atoms see a cliff there: the
  penalty drops to zero past the edge, and a search is pulled through it. So a
  lattice meant to wall off protein tapers to zero at the edge.
  `PenaltyLattice.boundary_max()` reports the largest edge value; `GaussianWall`
  applies a smooth window that makes it exactly zero. (A tapered lattice also
  removes the one place backends could differ: the CUDA search texture, like any
  border-mode texture, ramps over one cell outside its box.)
* The lattice is immutable and carries a content `digest`. Caches and prepared
  handles key on it.

### Rendering, spacing and frame

The screening engine uses a different field spacing per library bucket
(`engine.config.FIELD_SPACING_BY_WIDTH`), so one lattice cannot serve a whole
screen. The object a caller supplies is a `PenaltyField`: it has an `identity`
(a content hash that includes its placement) and `render(box_lo, box_hi,
spacing_a)`, which returns a lattice covering the query box plus the field's
own margin. Producers with an analytic form re-render at any spacing with no
resampling error. `PenaltySpec(field, mu)` is what `ScreenConfig.penalty`
carries; it renders on demand and remembers what it rendered.

The query lives in its own prepared frame (centroid at the origin, principal
axes along the coordinate axes; `prep.conformer.prep_conformer`), and that frame
is different for every query. A `QuerySet` therefore remembers the transform it
applied to each query (`QuerySet.frames`, one 4x4 per query, recorded by
`from_rdkit` and `from_arrays(frames=...)`; `conformer_frame` returns the same
transform for a raw conformer). A receptor given in the ligands' input frame (the
crystal or docking frame) is carried into each query's frame by
`PenaltySpec.for_receptor(producer, receptor, queries, mu)`, which builds one
field per query; `PenaltySpec.per_query(make, queries, mu)` does the same for a
custom producer. A spec holds either one field for every query or one per query;
the per-query count is checked against the screen, and a `QuerySet` without
recorded frames is refused by name. A single field applied to queries prepared
in different frames would put the wall in the wrong place for all but one, so it
is only for the case where the queries share a frame by construction. A receptor
placed by a transform that was not recorded cannot be returned to its own frame:
pass the transform to the producer as `frame` so it is part of `identity`.

The check that a per-query spec belongs to the queries being screened (a digest
of the recorded frames, so a reordered or different set is refused) runs in
`Engine.run` and `Engine.run_worker_owned_cpu`. It is exact, so a spec built
from in-memory molecules is refused for the same molecules read back from a
file whose coordinates were rounded: build the spec and the screen from the same
`load_queries` result. The raw-array entry points (`cpu.prepare_combo_shape_evaluators`, `cuda.score_pairs`,
`metal.score_pairs`) take arrays, not a
`QuerySet`, and can check only the count.

## 4. Producers

`GaussianWall(xyz, weights, beta)`: `W(x) = sum_k w_k exp(-beta_k |x - c_k|^2)`
on receptor atoms `c_k`, with an analytic value and gradient. With
`beta = ALPHA / 2` and `w = PAIR_PREFACTOR` (`reference.overlap`), a library
atom's penalty is exactly its shape overlap with the receptor atoms. A narrower
`beta` leaves ordinary contacts nearly alone while still repelling clashes, but
its force vanishes at a source's center, so very deep burial is weakly repelled.
Rendering truncates each source below `truncation` cubic Angstrom and applies the
edge taper.

`HingeWall(xyz, radii, probe_radius, contact_tolerance, length, weight,
smoothing, ...)`: a squared hinge on the signed gap `d(x) = min_k(|x - c_k| - r_k)`
to the receptor's van der Waals surface. A library atom at gap `probe_radius`
touches the receptor; the penetration is
`p = max(0, probe_radius - contact_tolerance - d)` and
`W = weight * (p / length)^2`, with `weight` in cubic Angstrom per library atom.
It is zero for every atom in ordinary contact or in solvent, grows quadratically
once an atom is pushed in, and its restoring force keeps growing with depth (no
plateau), which is the property the Gaussian wall lacks. The hard
minimum has a kink where the nearest receptor atom changes; `smoothing` replaces
it with a soft minimum, which matters when the search must move along a ridge.
The gradient is analytic. All of this lives in the one-time render: backends see
only the lattice. `load_receptor(path)` reads a PDB file (waters excluded by
default) into a `Receptor(xyz, radii)` with Bondi radii by element;
`HingeWall.from_receptor` and `GaussianWall.from_receptor` take it with a frame.

Other producers fit the same interface: they supply value and gradient on the
lattice. No backend sees the functional form.

### Choosing mu

`mu` is a dimensionless multiplier on `W`; the producer's `weight` carries the
cubic Angstrom per library atom. The score is `V' = V - mu * E`, with `V` and
`E` in cubic Angstrom, so `mu` scales the cost of every clash and `mu = 0` is the
unpenalized screen. Reference points for choosing it: one fully overlapped atom
pair contributes about 20.6 cubic Angstrom to `V`, a 15-heavy-atom ligand has
`V_AA` of about 640, and a default hinge atom sitting on a receptor atom has `W`
of 8.4. A `mu` of 4 to 32 therefore makes one such clash cost between about 1.5
and 13 atom pairs of overlap. `mu * (the lattice's largest node)` may not exceed 32752 on CUDA (its merged
search field is half precision) or 1e9 on the CPU; a larger weight is refused
with a message, not rounded or clamped. (The CPU limit is far above anything one
would calibrate; it exists so that a score always means something and so that no
ratio can be driven onto a sentinel value.) Calibrate `mu` against column 20 (`penalty_overlap = mu * E`) on a screen of
known binders: it is the volume the wall removed from each result.

### The penalty under a Tversky

The penalty is subtracted from the **cross** overlap and nothing else, so the
reported ratio under any selectable similarity (`roshambo3.similarity`) is that
similarity applied to `V'_AB`:

```
Tanimoto   T' = V' / (V_AA + V_BB - V')          the penalty enters twice
Tversky    T' = V' / (X*V_AA + (1-X)*V_BB)       the penalty enters once
```

`X` weights the QUERY self-overlap, as everywhere else. The penalty has no side
in that sense: `E` is a property of the library atoms against the receptor, and
it is not weighted by `X` itself. What `X` changes is **what the penalty is
measured against**:

* `X = 1` (`C/A`, "how much of the query is covered"): the denominator is the
  query's own volume, fixed for the query, so a clash costs the same score
  whatever the size of the library molecule. Compared with the Tanimoto, whose
  denominator grows with the library molecule, that is harsher on large ones.
* `X = 0` (`C/B`, "how much of the library molecule is covered"): the
  denominator is the library molecule's volume, so the cost of a clash is the
  FRACTION of the molecule that clashes. That is the normalization the wall
  itself suggests, because the wall acts on the library atoms.
* `X = 0.5` (Dice) sits between. The Tanimoto's sensitivity to the penalty is
  `E (A+B) / den^2` per unit of `mu`, which depends on the pose through `den`;
  a Tversky's is `E / (X*A + (1-X)*B)`, which does not.

Three consequences. **`mu` does not carry over between similarities**, and not
between values of `X`: calibrate it again (column 20 is the volume the wall
removed, and it is identical under every similarity). **`T'` is not bounded
below by -1** under a Tversky; the denominator does not grow with the
penalty, so a heavy wall drives it as far negative as `mu*E / den` allows
(`T' <= T` still holds, and `T'` is still not bounded above by 1 for `X != 0.5`).
And, in shape-only and mode 2, **nothing about the search changes**: it
maximizes `V - mu*E`, which is the argmax of both ratios at fixed
`V_AA, V_BB`, so the pose, the start and columns 3 to 20 are bit-identical
across similarities and only columns 0 to 2 differ
(`tests/test_penalty_similarity.py`). **In mode 3 this does not hold**: the
similarity is part of the objective there, so the poses differ and every column
can with them. The shape channel's descent weight is `1/den` under a Tversky,
a per-pair constant, but `(A+B)/den^2` under the Tanimoto, which depends on the
pose; so the wall's pull relative to color changes with the similarity, and
`mixing` needs recalibrating along with `mu`.

Two limits. Scores are unbounded below under a Tversky, so anything downstream
that treats `-1` or `[0, 1]` as special needs auditing. And `mu` is capped on
every backend (see "Choosing mu"), so a score cannot be driven to a magnitude
where its digits mean nothing.

## 5. Modes

The penalty is part of the shape channel, so it applies in every mode that
scores shape:

* **shape-only** and **shape-pose color rescore**: the pose search maximizes the
  penalized shape objective; column 0 equals column 1. Mode 2's defining
  property (pose, winning start and shape score identical to a shape-only run on
  the same inputs) holds when both runs carry the same penalty.
* **combo-optimal**: column 0 is `(1 - mixing) * T' + mixing * T_color`.
  At `mixing = 1` the penalty has no effect on the search or on any column but
  1, 3 and 20, which is intended: a caller who wants only color gets no steric
  term.

## 6. Reporting

**Provenance.** A row does not say that a wall was there, so a screen records it
the way it records the similarity. `Engine.run` stamps the penalty's identity
(the field(s) and `mu`; `None` for no penalty, which `mu = 0` also is, being the
baseline exactly) on the sink; `TopK.merge_sinks` refuses sinks stamped
differently; hits carry it as `QueryHits.penalty` and `to_table()` adds a
`penalty` column when any hit has one. A sink that cannot carry the stamp is
refused under a penalty rather than silently losing it. Sinks handed to a
`cpu_worker` run are only requests (that route returns its results directly), so
merging those goes through `TopK.merge` on the returned arrays, which cannot
check provenance; `merge_sinks` says so instead of failing obscurely.

**One field, many queries.** A spec built from a single field serves every
query, as a statement about each query's PREPARED frame. That is right for a
wall written in prepared coordinates and wrong for a receptor in the input
frame, where it is a different wall in every query's frame and all but one are
misplaced with no other symptom. The two cannot be told apart from the spec, so
it is accepted; when the `QuerySet` records differing frames the screen warns.
For a receptor, build the spec per query with `PenaltySpec.for_receptor`, which
is checked against the queries it was built for.

## 7. Backends

**The merge.** In the reduced frame (`NUMERICS_POLICY.md` §4) a lattice node
stores `W / SHAPE_PREFACTOR` as its value and `grad W / (SHAPE_PREFACTOR *
COORD_SCALE)` as its gradient (`d/du`, `u = COORD_SCALE * x`), the same
quantities in the same frame as the query field's own nodes. The merged field
is the query's prefiltered field minus `mu` times those nodes, subtracted in
fp32 before any half rounding. The penalty lattice is the master grid: the
merged lattice has its node positions, extended by whole cells to cover the
query's own padded box, so the query field is never truncated. The search then
samples one lattice and no sampler changes.

**CPU.** Supported on the worker route for shape-only, shape-pose color rescore
and combo scoring, under both final-start policies, on every field sampler
arm. The evaluator keeps the penalty lattice alone as well, and every exact
rescore (per start, winner, fixed-pose replay) subtracts `mu * E` from it, so
start selection and the written row agree. The analytic shape backends have no
lattice and refuse a penalty by name. A prepared handle carries its penalty;
the engine's query-context cache keys on the spec's identity.

**CUDA.** Supported on the `FIELD` pose search for the default dispatch cells
(shape-only, mode 2, mode 3 with and without staged color), through the
engine and through `cuda.score_pairs(penalty=...)`. The fill kernel merges in
fp32 and rounds once to the half4 search texture. The reported `E` samples the
penalty lattice alone, in software, on its raw float32 nodes: exactly the
lattice's trilinear interpolant, not the hardware filter's 8-bit weights. The
penalty adds a compile-time specialization of the default cells, so a screen
without one runs the kernels that shipped (bit-identical). Not supported: the
`ANALYTIC` search, non-default dispatch cells, and combination with start
metadata; each is refused by name. The device field cache keys on the lattice
digest and `mu`.

**Metal.** Implemented, **unverified on hardware**: written on Linux and never
compiled or run on an Apple GPU. The shader code is in its own file
(`_metal_src/penalty.metal`) and is appended to the kernel source only for a
context created with `penalty_kernels=True`, so a context without a penalty
compiles exactly the source it always did. A `merge_penalty` kernel subtracts
`mu` times the penalty nodes from the built query field, in fp32 before the
texture packing; a `penalty_post` kernel then evaluates `E` at each row's
reported pose, in software on the raw float32 nodes, and rewrites columns 0, 1,
3 and 20, before anything reads the rows (including the device top-K). Field
search only. `tests/test_penalty_metal.py` holds what can be checked on Linux
(the merged geometry every backend shares, the shader source's structure, a
NumPy emulation of the kernels' indexing and arithmetic) and the hardware
contract test to run on a Mac (`ROSHAMBO3_REQUIRE_METAL=1` forbids skipping).
Until that has passed, treat Metal penalty scores as unvalidated. For that
reason it is opt-in: set `ROSHAMBO3_ALLOW_UNVERIFIED_METAL_PENALTY=1` to use it,
otherwise a penalty on Metal is refused by name before anything is compiled.

**Agreement.** CPU and CUDA agree on `E` at a pose to fp32 rounding and on the
reported shape channel in ranked output; poses differ slightly because the CUDA
search texture is half precision. The synthetic test wall gives CPU and CUDA
the same mean `T'` (0.3400 against 0.3400) and a correlation of 0.99999 over
128 pairs.

## 8. Limits

* **The wall only exists near the query.** A producer renders over the query's
  bounding box plus `pad_a` (default 12 A) on every side, and tapers to zero over
  the outer `taper_a` (default 4 A), so the wall is at full strength only out to
  `pad_a - taper_a` (8 A) beyond the query box and is exactly zero past `pad_a`.
  Library molecules are posed on the query, but a large molecule, or a long
  tail of one, can have atoms farther from the query box than that. Those atoms
  pay a weakened penalty in the taper band (where the taper's own gradient also
  pushes them outward, through whatever the wall stood for) and nothing beyond
  it, so a fragment-sized query screened against a library with much larger
  molecules under-penalizes them and can report `penalty_overlap = 0` for a pose
  inside the receptor. **Set `pad_a` for the library you are screening**:
  `pad_a - taper_a` should cover the farthest a library atom can sit from the
  query's bounding box, which is roughly the largest atom distance from the
  centroid in the library minus the query's half-size, plus a few Angstrom for
  the translation the search applies. Nothing computes this for you: the
  engine does not scan the library before a screen, and the corpus does not
  carry the statistic. If you know the library's largest molecule (a property
  filter at preparation time gives it), pass the margin to the producer
  (`HingeWall(..., pad_a=...)`, or as a keyword of `PenaltySpec.for_receptor`).
  The cost of a larger `pad_a` is memory and render time, which grow with its
  cube, against the `max_nodes` guard.
* **mu has an upper bound on CUDA.** The merged search field is half precision;
  `mu` times the lattice's largest stored node must stay under 32752 (half the
  half-precision range, leaving room for the query field), and the CUDA route
  refuses a larger weight by name instead of letting nodes round to infinity.
  The CPU falls back to a float32 field instead. Practical weights are orders
  of magnitude below it (a default hinge atom on a receptor atom is 8.4).
* **Receptor radii are Bondi neutral radii by element**, including metal ions
  (calcium 2.31, magnesium 1.73 A), so a ligand atom coordinating a metal at its
  usual 2.0 to 2.4 A pays a small penalty. Pass `radii=` to `load_receptor`, or
  drop the ions, to change that.
* Only the shape channel: a penalty between typed color features is not
  implemented.
* `W >= 0` only; a signed field (a reward) is refused.
* Memory: a lattice costs 16 bytes per node on the host (values and gradients)
  and again, merged, in the query field; the engine's preflight bound counts
  both.
* The quality of the pose search near a wall depends on grid spacing as the
  value-versus-gradient mismatch in section 3 says.

## 9. What the tests check

`tests/test_penalty_reference.py`: sign and subtraction; the Gaussian wall with
alpha widths is the receptor overlap volume; contact, clash and burial ordered
with contact nearly free; a substituent into a slab versus into solvent at equal
anchor fit; open solvent costs nothing; lattice versus analytic wall and its
grid error against spacing; stored gradients versus the analytic gradient at the
nodes; the taper zeroes the edge and leaves the core alone; the stored-gradient
pose derivative against central differences in axis-angle coordinates; `mu = 0`
and no-field equal the baseline; shape-only keeps column 0 equal to column 1;
the denominator never shrinks; `mixing = 1` ignores the penalty; frames
round-trip.

`tests/test_penalty_reference.py` also covers the hinge: zero in contact,
quadratic push-in, restoring force against depth compared with the Gaussian
wall, the soft minimum removing the kink, gradient against finite differences,
lattice versus analytic form, substituent into protein versus solvent, and
receptor loading. `tests/test_penalty_query_frames.py`: the recorded frame is
the preparation transform; a `QuerySet` without frames is refused; per-query
fields and count checks.

`tests/test_penalty_alignment.py` is the end-to-end check that the penalty does
the right thing, on the CPU worker route and on CUDA with the same assertions. A
molecule is searched against itself, so the unpenalized answer is known (identity
pose, Tanimoto 1). A receptor atom is placed exactly on one terminal atom of the
ligand, given in the ligand's input frame, and a hinge wall is built from it
with `for_receptor`. The checks: the clash is real (large penalty volume and a
penalized score far below 1 at the identity pose); the search avoids it (less
penalty, the clashing atom moved away, penalized Tanimoto above the penalized
identity pose); the effect is monotone over `mu` of 0, 0.5, 2, 8, 32; an
independent float64 Nelder-Mead optimizer on the reference objective finds the
same optimum (0.8409 against the engine's 0.8403 at `mu = 8`); and a wall far
from the ligand changes nothing. Measured on ibuprofen: at `mu = 8` the
penalized Tanimoto is 0.840 against 0.794 at the identity pose, with the clashing
atom moved 0.8 Angstrom; at `mu = 32` it is 0.717 against 0.371, moved 2.0
Angstrom, and the raw shape Tanimoto falls to 0.785. CPU and CUDA agree.

`tests/penalty_field.cpp` (via `tests/test_cpu_penalty_field.py`): the native
merge equals the unmerged field minus `mu` times the penalty term to rounding;
the stored gradient is the reduced-frame derivative of the stored value (a
missing `COORD_SCALE` would show as a 0.78 ratio); `E` at a pose against an
independent double-precision oracle; the merged geometry covers the query box;
every field arm; refusals.

`tests/test_cpu_penalty_field.py`: reported columns against the reference for
both final-start policies; `mu = 0` bit-identical; the search follows the
penalty (shape-only and combo); combo rows across grains 0, 11 and 16;
`mixing = 1` invariance; the public worker route; refusals.

`tests/test_penalty_cuda.py`: the same contract on both GPUs, `mu = 0`
bit-identity, the search effect, cache invalidation, CPU/CUDA agreement,
negative scores through the device top-K, the engine route, refusals.

`tests/test_penalty_metal.py`: see section 7.

`tests/test_penalty_column.py` and `tests/test_score_layout.py`: the new column
is exactly zero without a penalty on every row writer, and the layout has one
definition.
