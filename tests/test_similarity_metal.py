"""Tversky on Metal.

READ THIS FIRST. The device tests in this file were written on a machine with no
Apple GPU and no Metal compiler, and had never been executed when they were
committed. They are here so that the Apple runner (`.github/workflows/metal.yml`)
can verify the shader the first time it sees it, without anyone having to write
the tests after the fact. If one of them fails there, that is information about
the shader, not necessarily about the test -- and neither has been established.

The first group needs no device and runs on every platform. That is where most
of what can be pinned from here is pinned, because the specific risks of this
backend are of a kind a text check can see:

* `struct Params` in kernels.metal and `_params()` in metal.py are ONE layout
  written twice. A field added to one and not the other is read as garbage, not
  refused. Every other backend takes these values as typed arguments; this one
  takes them as a flat array of words.
* The shader's default path must not drift. An earlier version of this change
  moved the shipped combo weight by re-associating `(1-m)*sum*sum/(ds*ds)`, and
  nothing but a bit-exact comparison would have noticed.
"""
import re

import numpy as np
import pytest

from roshambo3.scores import N_SCORE_COLUMNS
from roshambo3 import similarity as S
from roshambo3.backend import metal
from roshambo3.backend.spec import ColorPlacement

TAN_COMBO, TAN_SHAPE, TAN_COLOR = 0, 1, 2
OV_S, OV_C, SQ_S, SL_S, SQ_C, SL_C = 3, 4, 5, 6, 7, 8


# --------------------------------------------------------------------------
# No device needed.
# --------------------------------------------------------------------------

def _struct_fields():
    source = metal._SOURCE.read_text()
    body = re.search(r"struct Params\s*\{(.*?)\};", source, re.S).group(1)
    body = re.sub(r"//[^\n]*", "", body)  # comments carry semicolons and colons
    fields = []
    for decl in re.finditer(r"\b(uint|float)\s+([^;]+);", body):
        for name in decl.group(2).split(","):
            fields.append((decl.group(1), name.strip()))
    return fields


def _pack(**coefficients):
    return metal._params(1, 8, 1, 8, 3, 0, 0, 1, 0, 1, 25, 4, 1,
                         0.5, 0.1, 0.4, 8.0, **coefficients)


def test_the_packing_and_the_struct_have_the_same_number_of_words():
    fields = _struct_fields()
    assert len(fields) == len(_pack()), (
        "struct Params and metal._params() disagree about the layout; the "
        "device would read the difference as garbage rather than refuse it")


def test_the_named_fields_sit_where_the_packing_puts_them():
    names = [n for _, n in _struct_fields()]
    # the four floats packed from `mixing, lrq, lrt, padding`
    assert names[16:20] == ["mixing", "lrq", "lrt", "padding"]
    # indices metal.py writes by literal position
    source = re.sub(r"\s+", " ", open(metal.__file__).read())
    assert names.index("pair_begin") == 20
    assert "batch_params[20] = pair_begin" in source
    assert names[9] == "pairs" and "batch_params[9] = pair_end-pair_begin" in source
    assert names[14:16] == ["texture_query_begin", "texture_query_count"]


def test_the_similarity_coefficients_are_the_last_three_words():
    names = [n for _, n in _struct_fields()]
    assert names[-3:] == ["sim_wa", "sim_wb", "sim_wc"]
    tail = lambda words: words[-3:].view(np.float32)  # noqa: E731
    np.testing.assert_array_equal(tail(_pack()), [1.0, 1.0, -1.0])
    for x in (0.0, 0.3, 1.0):
        np.testing.assert_array_equal(
            tail(_pack(sim_wa=x, sim_wb=1.0 - x, sim_wc=0.0)),
            np.float32([x, 1.0 - x, 0.0]))


def test_adding_the_coefficients_moved_no_earlier_word():
    """Appending, not inserting, is what keeps every existing offset valid."""
    default, tversky = _pack(), _pack(sim_wa=1.0, sim_wb=0.0, sim_wc=0.0)
    np.testing.assert_array_equal(default[:-3], tversky[:-3])


def _shader():
    return metal._SOURCE.read_text()


def test_no_ratio_in_the_shader_bypasses_the_similarity_helpers():
    """`tanimoto(` may appear exactly twice: its definition, and the call
    inside `r3_sim_ratio`'s default branch. Any third use is a ratio that
    ignores the similarity -- the mode 2 rescore bug, in another language."""
    source = _shader()
    assert len(re.findall(r"\btanimoto\(", source)) == 2
    assert re.search(r"return tanimoto\(v, a \+ b\);", source)
    # the reported ratios, the selection key and the weights all use the helpers.
    # Counted as CALLS: the definitions are excluded, or deleting a call site
    # would be hidden by the definition that remains.
    calls = lambda name: (len(re.findall(rf"\b{name}\(", source))  # noqa: E731
                          - len(re.findall(rf"\bfloat {name}\(", source)))
    assert calls("r3_sim_ratio") >= 4     # reported shape + color, selection x2
    assert calls("r3_sim_weight") >= 2    # shape and color descent weights


def test_the_penalty_post_pass_carries_the_whole_params_struct():
    """`PenaltyPostParams` is `Params` followed by `mu`. The host builds it from
    the params words, so it must take ALL of them: a fixed-length slice reads
    `mu` from inside `Params` as soon as `Params` grows (it did, when the
    similarity coefficients were appended)."""
    import re as _re
    shader = (metal._SOURCE.parent / "penalty.metal").read_text()
    body = _re.search(r"struct PenaltyPostParams\s*\{(.*?)\};", shader, _re.S).group(1)
    assert _re.findall(r"\b(Params|float)\s+(\w+);", body) == [("Params", "p"), ("float", "mu")]
    source = _re.sub(r"\s+", " ", open(metal.__file__).read())
    assert "np.concatenate((params, mu.reshape(1)" in source
    assert "params[:2" not in source


def test_the_penalized_ratio_goes_through_the_similarity_helper():
    shader = (metal._SOURCE.parent / "penalty.metal").read_text()
    assert "tanimoto(" not in shader
    assert "r3_sim_ratio(" in shader


def _config(**kw):
    from roshambo3.engine.config import ScreenConfig
    return ScreenConfig(**kw)


def test_screen_args_forwards_the_similarity():
    """`screen_args` keeps a whitelist and builds a dict: two lists that must
    agree. A name in the first and not the second is accepted and then dropped,
    so a Tversky screen would be scored as a Tanimoto and labelled Tversky."""
    got = metal.screen_args(_config(similarity="tversky", tversky_weight=0.25),
                            32, 32, 32)
    assert got["similarity"] == "tversky" and got["tversky_weight"] == 0.25
    default = metal.screen_args(_config(), 32, 32, 32)
    assert default["similarity"] == "tanimoto"
    assert default["tversky_weight"] is None


def test_what_screen_args_forwards_score_pairs_accepts():
    import inspect
    accepted = set(inspect.signature(metal.score_pairs).parameters)
    forwarded = set(metal.screen_args(_config(similarity="tversky",
                                              tversky_weight=0.5), 32, 32, 32))
    assert not (forwarded - accepted), forwarded - accepted


def test_the_default_weight_keeps_its_original_association():
    """The shipped combo weight, character for character.

    `(1 - p.mixing) * sum.x * sum.x / (ds * ds)` evaluates as
    `(((1-m)*sum)*sum)/(ds*ds)`. Routing it through a helper would produce
    `(1-m)*((sum*sum)/(d*d))`: the same value in exact arithmetic and a different
    float32 rounding, so a declared numerics change on a path meant to be
    untouched. Only a bit-exact comparison against a build of the parent would
    catch it dynamically; this catches the cause.
    """
    source = _shader()
    assert source.count("ws = ds > 0 ? (1 - p.mixing) * sum.x * sum.x / (ds * ds) : 0;") == 1
    assert source.count("wc = dc > 0 ? p.mixing * sum.y * sum.y / (dc * dc) : 0;") == 1


def test_the_default_ratio_keeps_the_literal_tanimoto_expression():
    source = _shader()
    assert re.search(r"float den = sum - v;\s*return den > 0 \? v / den : 0;",
                     source), "tanimoto() itself must not change"


def test_the_residual_weight_is_not_a_square_for_a_tversky():
    """sum/den, not (sum/den)^2: the gradients reaching the weight are already
    divided by their channel's S_AA + S_BB, so the Tversky residual collapses to
    `sum/den`. Written as the general `num*sum/(den*den)` with num == den."""
    source = _shader()
    body = re.search(r"float r3_sim_weight\(.*?\n}\n", source, re.S).group(0)
    assert "num * sum / (den * den)" in body


# --------------------------------------------------------------------------
# Needs an Apple GPU. NEVER EXECUTED when committed -- see the module docstring.
# --------------------------------------------------------------------------

from tests.test_metal import ctx, fixture  # noqa: E402,F401  (fixtures)


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint8)


def _tol(want, n_ulp):
    return n_ulp * np.spacing(np.maximum(np.abs(want), 1e-30).astype(np.float32))


@pytest.mark.parametrize("x", [0.0, 0.5, 1.0])
def test_shape_only_tversky_leaves_the_search_alone(ctx, x):
    a, _ = fixture()
    a = dict(a, color=False, mixing=0)
    base = metal.score_pairs(**a, context=ctx)
    got = metal.score_pairs(**a, context=ctx, similarity="tversky",
                            tversky_weight=x)
    moved = [c for c in range(2, N_SCORE_COLUMNS)
             if not np.array_equal(_bits(base[:, c]), _bits(got[:, c]))]
    assert moved == [], f"X={x} moved columns {moved}"
    c = S.coefficients("tversky", x)
    want = np.array([S.evaluate(float(r[OV_S]), float(r[SQ_S]), float(r[SL_S]), c)
                     for r in got])
    assert np.all(np.abs(got[:, TAN_SHAPE].astype(np.float64) - want)
                  <= _tol(want, 16))


@pytest.mark.parametrize("placement", [ColorPlacement.AT_POSE,
                                       ColorPlacement.IN_GRADIENT],
                         ids=["rescore", "combo"])
@pytest.mark.parametrize("x", [0.0, 0.5, 1.0])
def test_color_and_combination_report_the_similarity(ctx, placement, x):
    a, _ = fixture()
    got = metal.score_pairs(**a, context=ctx, color_placement=placement,
                            similarity="tversky", tversky_weight=x)
    assert np.isfinite(got).all()
    c = S.coefficients("tversky", x)
    ts = np.array([S.evaluate(float(r[OV_S]), float(r[SQ_S]), float(r[SL_S]), c)
                   for r in got])
    tc = np.array([S.evaluate(float(r[OV_C]), float(r[SQ_C]), float(r[SL_C]), c)
                   for r in got])
    for col, want in ((TAN_SHAPE, ts), (TAN_COLOR, tc),
                      (TAN_COMBO, 0.5 * ts + 0.5 * tc)):
        assert np.all(np.abs(got[:, col].astype(np.float64) - want)
                      <= _tol(want, 64))


def test_naming_the_tanimoto_is_the_same_as_not_naming_it(ctx):
    a, _ = fixture()
    for placement in (ColorPlacement.AT_POSE, ColorPlacement.IN_GRADIENT):
        omitted = metal.score_pairs(**a, context=ctx, color_placement=placement)
        named = metal.score_pairs(**a, context=ctx, color_placement=placement,
                                  similarity="tanimoto")
        np.testing.assert_array_equal(_bits(omitted), _bits(named))


@pytest.mark.parametrize("kwargs", [
    dict(similarity="tversky"),
    dict(similarity="tversky", tversky_weight=2.0),
    dict(similarity="tanimoto", tversky_weight=0.5),
    dict(similarity="dice"),
])
def test_a_bad_similarity_is_refused_not_scored(ctx, kwargs):
    a, _ = fixture()
    with pytest.raises(ValueError):
        metal.score_pairs(**a, context=ctx, **kwargs)


@pytest.mark.parametrize("arm", ["symmetric", "adversarial"])
@pytest.mark.parametrize("name,kw", [
    ("tanimoto", {}),
    ("tversky", dict(similarity="tversky", tversky_weight=1.0))])
def test_mode_3_places_a_fragment_where_shape_cannot(ctx, arm, name, kw):
    """A behavioral exercise of Metal's residual channel weight -- not a proof.
    A wrong relative weight between the channels still compiles and runs and
    can steer mode 3 to the wrong place, which this would notice if the error
    were gross; a modest error could still recover the toy's pose.

    NEVER EXECUTED when committed -- see the module docstring. The input layout
    is copied from tests/test_metal.py::fixture (library tiled to 32 rows,
    contiguous atoms then features, `library_color_offset` at the end of the
    real atoms), so a failure here is more likely to be the shader than the
    plumbing, but neither is established.
    """
    from roshambo3.layout import tile32
    from tests.fragment_cases import (CONVENTION_REL_TOL, build, feature_errors,
                                      recovered_fraction)
    arrays, qf, lib, qr = build(arm, n=32)
    a = dict(arrays, library_coords=tile32(arrays["library_coords"]),
             color=True, mixing=0.5, library_color_offset=12,
             library_tile_mode=1)
    rows = metal.score_pairs(**a, context=ctx,
                             color_placement=ColorPlacement.IN_GRADIENT,
                             steps=25, **kw)
    dist, conv = feature_errors(rows, qf, lib, qr)
    assert conv.max() < CONVENTION_REL_TOL, "pose convention not validated"
    assert recovered_fraction(dist) >= 0.95
