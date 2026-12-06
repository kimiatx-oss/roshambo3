"""The score row has one native definition, and it agrees with scores.py.

``backend/score_layout.h`` is the single place native code (CPU, CUDA, and the
Metal source metal.py assembles) takes the row width and column positions from.
``roshambo3/scores.py`` is the Python definition. These tests are what keep the
two equal, check the built extensions against them, and refuse a native source
that goes back to spelling the width as a literal.
"""
import hashlib
import importlib
import pathlib
import re

import pytest

from roshambo3 import scores

BACKEND = pathlib.Path(scores.__file__).parent / "backend"
HEADER = BACKEND / "score_layout.h"


def _header_macros():
    out = {}
    for line in HEADER.read_text().splitlines():
        m = re.match(r"#define\s+(R3_\w+)\s+(\d+)\s*$", line)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def test_the_header_width_is_the_python_width():
    assert _header_macros()["R3_N_SCORE_COLUMNS"] == scores.N_SCORE_COLUMNS


def test_every_header_column_is_the_python_column():
    macros = _header_macros()
    expected = {
        "R3_COL_" + name.upper(): index
        for name, index in scores.COLUMN_INDEX.items()
    }
    expected["R3_COL_POSE_QUAT"] = scores.POSE_QUAT.start
    expected["R3_COL_POSE_TRANSLATION"] = scores.POSE_TRANSLATION.start
    expected["R3_COL_START_QUAT"] = scores.START_QUAT.start
    columns = {k: v for k, v in macros.items() if k.startswith("R3_COL_")}
    assert columns == expected


def test_the_record_dtype_spans_the_row():
    assert scores.SCORE_DTYPE.itemsize == 4 * scores.N_SCORE_COLUMNS
    assert scores.POSE_QUAT.stop == scores.POSE_TRANSLATION.start
    assert scores.POSE_TRANSLATION.stop == scores.START_QUAT.start
    assert scores.START_QUAT.stop == scores.PENALTY_OVERLAP
    assert scores.PENALTY_OVERLAP == scores.N_SCORE_COLUMNS - 1
    assert scores.BASELINE_COLUMNS == slice(0, scores.PENALTY_OVERLAP)


@pytest.mark.parametrize("module", ["_roshambo3_cpu", "_roshambo3_cuda"])
def test_a_built_extension_reports_the_python_width(module):
    try:
        ext = importlib.import_module(f"roshambo3.{module}")
    except ImportError:
        pytest.skip(f"{module} is not built")
    assert ext.__n_score_columns__ == scores.N_SCORE_COLUMNS


def test_the_metal_source_gets_its_width_from_scores():
    from roshambo3.backend import metal

    source = metal._SOURCE.read_text()
    # No default: a missing definition must fail to compile, not stride wrongly.
    assert re.search(r"#ifndef R3_N_SCORE_COLUMNS\s+#error", source)
    assert "#define R3_N_SCORE_COLUMNS" not in source


# A native source that spells the row width as a literal again. Each pattern is
# one way the old code did it: a stride multiply, a default argument, a loop
# bound over a row, or a byte count of one row.
#
# 21 appears in unrelated code (a packed 6x6 symmetric matrix has 21 entries),
# so only the forms that unambiguously mean "a score row" are matched at the
# current width, while the old width, 20, is matched in every form.
_LITERAL_WIDTH = [
    re.compile(r"\*\s*2[01]\b(?!\s*\.)"),
    re.compile(r"\bd[vV]\s*=\s*2[01]\b"),
    re.compile(r"\b[A-Za-z_]\w*\s*<\s*20\s*[;)]"),
    re.compile(r"\[\s*20\s*\]"),
    re.compile(r"\bScoreColumns\s*=\s*2[01]\b"),
    re.compile(r"\bN_SCORE_COLUMNS\s*=\s*2[01]\b"),
]


def _code_lines(path):
    in_block = False
    for number, line in enumerate(path.read_text().splitlines(), 1):
        stripped = line.strip()
        if in_block:
            if "*/" in stripped:
                in_block = False
            continue
        if stripped.startswith("/*") and "*/" not in stripped:
            in_block = True
            continue
        if stripped.startswith(("//", "///", "*")):
            continue
        yield number, line.split("//", 1)[0]


def test_native_sources_do_not_spell_the_width_as_a_literal():
    offenders = []
    for sub in ("_cpu_src", "_cuda_src", "_metal_src"):
        for path in sorted((BACKEND / sub).iterdir()):
            if path.suffix not in {".cpp", ".hpp", ".cu", ".cuh", ".metal", ".mm"}:
                continue
            for number, line in _code_lines(path):
                if any(p.search(line) for p in _LITERAL_WIDTH):
                    offenders.append(f"{path.name}:{number}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


def test_the_shared_layout_header_is_part_of_every_backend_source_stamp(tmp_path):
    """The header lives beside the backend subtrees, so it is in none of them;
    each subtree's content hash folds it in, or a change to the row width would
    compile into a binary whose stamp did not move."""
    from scripts.source_stamp import source_content_hash

    backend = tmp_path / "backend"
    for sub in ("_cpu_src", "_cuda_src"):
        (backend / sub).mkdir(parents=True)
        (backend / sub / "k.cpp").write_text("int x;\n")
    (backend / "score_layout.h").write_text("#define R3_N_SCORE_COLUMNS 21\n")
    before = {s: source_content_hash(backend / s) for s in ("_cpu_src", "_cuda_src")}
    (backend / "score_layout.h").write_text("#define R3_N_SCORE_COLUMNS 22\n")
    after = {s: source_content_hash(backend / s) for s in ("_cpu_src", "_cuda_src")}
    assert all(before[s] != after[s] for s in before)
    # a tree with no sibling header hashes exactly as it always did
    lone = tmp_path / "elsewhere"
    lone.mkdir()
    (lone / "k.cpp").write_text("int x;\n")
    expected = hashlib.sha256()
    expected.update(b"k.cpp\0")
    expected.update(hashlib.sha256(b"int x;\n").hexdigest().encode())
    expected.update(b"\0")
    assert source_content_hash(lone) == expected.hexdigest()


def test_an_uncommitted_edit_to_the_shared_header_makes_the_stamp_dirty(tmp_path):
    import shutil
    import subprocess

    from scripts.source_stamp import DIRTY_CLEAN, DIRTY_YES, git_provenance

    if shutil.which("git") is None:
        pytest.skip("no git")
    backend = tmp_path / "backend"
    (backend / "_cpu_src").mkdir(parents=True)
    (backend / "_cpu_src" / "k.cpp").write_text("int x;\n")
    (backend / "score_layout.h").write_text("#define R3_N_SCORE_COLUMNS 21\n")

    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t",
                        "-c", "user.email=t@example.invalid", *args],
                       check=True, capture_output=True)

    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "x")
    clean = git_provenance(tmp_path, "backend/_cpu_src", "cpu")
    assert clean["cpu_src_dirty"] == DIRTY_CLEAN
    (backend / "score_layout.h").write_text("#define R3_N_SCORE_COLUMNS 22\n")
    dirty = git_provenance(tmp_path, "backend/_cpu_src", "cpu")
    assert dirty["cpu_src_dirty"] == DIRTY_YES
    assert any("score_layout.h" in f for f in dirty["cpu_src_dirty_files"])


_PY_LITERAL_WIDTH = (
    re.compile(r"[*]\s*80\b"),                    # row bytes
    re.compile(r"\b80\)"),                        # a lone 80-byte record
    re.compile(r"np\.(?:zeros|empty|full)\(\([^()]*,\s*20\)"),
)


def test_python_hosts_do_not_spell_the_row_width_or_bytes_as_a_literal():
    """The native sources are scanned above; the Python hosts size the buffers
    those sources write, and a literal 80 there is a buffer one column short."""
    offenders = []
    for path in sorted(BACKEND.glob("*.py")):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("#", 1)[0]
            if any(p.search(code) for p in _PY_LITERAL_WIDTH):
                offenders.append(f"{path.name}:{number}: {line.strip()}")
    assert not offenders, "\n".join(offenders)
