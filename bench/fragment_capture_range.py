#!/usr/bin/env python3
"""How far color guidance reaches: fragment recovery against required travel.

The toy of `tests/fragment_cases.py` (a ring with one feature against a two-ring
molecule carrying that feature at one end) with the ring separation `d` as the
knob: the library has to translate by `d` to put its feature on the query's.
For each `d` and step count this reports the fraction of 32 jittered library
variants whose reported pose lands the feature within 0.6 A of the query
feature, under mode 3 (color in the gradient), and for shape-only at the
shortest step count as the flat-landscape control.

CPU only, Tversky X=1 (the ref-weighted case the feature was built for). It is a
statement about this toy, not a hit rate; the user guide cites it for the shape
of the falloff and for nothing more.

    python bench/fragment_capture_range.py [--seed 11] [--n 32]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roshambo3.backend import cpu  # noqa: E402
from roshambo3.reference.color import MODE_COMBO_OPTIMAL  # noqa: E402
from tests.fragment_cases import build, feature_errors, recovered_fraction  # noqa: E402

DISTANCES = (2.5, 3.5, 4.5, 5.5, 6.5, 8.0)
STEPS = (25, 100, 400)
TVERSKY = dict(similarity="tversky", tversky_weight=1.0)


def _recovered(arm, d, n, seed, steps, **kw):
    arrays, qf, lib, qr = build(arm, n=n, seed=seed, separation=d)
    rows = cpu.score_pairs(**arrays, steps=steps, start_mode=1, **TVERSKY, **kw)
    return recovered_fraction(feature_errors(rows, qf, lib, qr)[0])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--arm", default="symmetric",
                    choices=("symmetric", "adversarial"))
    a = ap.parse_args()
    print(f"arm={a.arm}  n={a.n}  seed={a.seed}  Tversky X=1  (CPU, mode 3)")
    head = "  ".join(f"steps={s:<4d}" for s in STEPS)
    print(f"{'travel (A)':>10s}  {head}  shape-only@{STEPS[0]}")
    for d in DISTANCES:
        cells = [_recovered(a.arm, d, a.n, a.seed, s, color=True, mixing=0.5,
                            color_mode=MODE_COMBO_OPTIMAL) for s in STEPS]
        control = _recovered(a.arm, d, a.n, a.seed, STEPS[0], color=False,
                             mixing=0.0)
        print(f"{d:10.1f}  " + "  ".join(f"{c:10.2f}" for c in cells)
              + f"  {control:13.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
