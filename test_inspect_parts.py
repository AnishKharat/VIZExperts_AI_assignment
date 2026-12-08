"""Checks the pipeline against the defects planted in the provided test images.

Run:  python -m pytest -q
"""
import os

import pytest

import inspect_parts as ip

FRONT_FASTENERS = [6, 7, 8, 9, 10, 22, 23, 24, 25, 26]  # case 1: 5 washers + 5 hex nuts on the front face


@pytest.fixture(scope="module")
def emb():
    return ip.Embedder()


def run(emb, case, photo, tmp_path):
    parts, hidden, cc = ip.inspect(case, photo, emb, str(tmp_path))
    assert cc > 0.4, "registration failed"
    assert os.path.exists(tmp_path / "summary.jpg") and os.path.exists(tmp_path / "report.csv")
    return {v: p["status"] for v, p in parts.items()}, hidden


def test_part_type():
    assert ip.part_type("hex nut style 1 gradeab_iso-7_BRep_1.019") == "hex nut style 1 gradeab_iso-7_brep"
    assert ip.part_type("Nuts_M10_5") == "nuts_m10"
    assert ip.part_type("Side cover-1") == ip.part_type("Side cover 2")


def test_clean_reference_has_no_defects(emb, tmp_path):
    st, _ = run(emb, "data", "BG_00.png", tmp_path)
    assert all(st[v] == "OK" for v in FRONT_FASTENERS), st


def test_removed_bolt_is_missing(emb, tmp_path):
    st, _ = run(emb, "data", "BG_00_TestImage.png", tmp_path)
    assert st[10] == "MISSING" and st[24] == "MISSING"  # top-right washer + nut removed
    assert all(st[v] == "OK" for v in FRONT_FASTENERS if v not in (10, 24)), st


def test_swapped_bolt_is_flagged(emb, tmp_path):
    st, _ = run(emb, "data", "BG_00_TestImage2.png", tmp_path)
    assert st[24] != "OK" and st[10] != "OK"  # top-right bolt replaced by a moved/rotated one
    assert all(st[v] == "OK" for v in FRONT_FASTENERS if v not in (10, 24)), st


def test_replaced_nut_is_flagged(emb, tmp_path):
    st, _ = run(emb, "data", "BG_00_TestImage3.png", tmp_path)
    assert st[25] != "OK"  # top-left nut replaced with a different object
    assert all(st[v] == "OK" for v in FRONT_FASTENERS if v not in (7, 25)), st


def test_case2_empty_holes(emb, tmp_path):
    st, hidden = run(emb, "data/TestCase2", "BG_00.png", tmp_path)
    assert st[30] == "MISSING" and st[31] == "MISSING"  # top two plate bolts absent
    assert st[28] == "OK" and st[29] == "OK"
    assert 26 in hidden  # Bolts_M8_6 is not visible from this viewpoint
