"""Tranche 7b : les chemins de fichier peuvent être des ``pathlib.Path``."""

import pytest

from automata_extensions.fa.mixins.visualisation import _find_dot
from automata_samples import line, nondet

needs_dot = pytest.mark.skipif(_find_dot() is None, reason="Graphviz absent")


@pytest.mark.parametrize("extension", ["dot", "tex", "svg"])
def test_save_accepts_path_objects(tmp_path, extension):
    target = tmp_path / f"automate.{extension}"
    line().save(target)
    assert target.stat().st_size > 0


@needs_dot
@pytest.mark.parametrize("extension", ["png", "pdf"])
def test_save_accepts_path_objects_with_graphviz(tmp_path, extension):
    target = tmp_path / f"automate.{extension}"
    nondet().save(target)
    assert target.stat().st_size > 0


def test_save_same_result_for_str_and_path(tmp_path):
    as_text = tmp_path / "a.svg"
    as_path = tmp_path / "b.svg"
    line().save(str(as_text))
    line().save(as_path)
    assert as_text.read_text(encoding="utf-8") == \
        as_path.read_text(encoding="utf-8")


def test_other_writers_accept_path_objects(tmp_path):
    line().svg(tmp_path / "x.svg", engine="native")
    line().animate("ab", tmp_path / "x.html")
    assert (tmp_path / "x.svg").exists()
    assert (tmp_path / "x.html").exists()


def test_save_rejects_unknown_extension(tmp_path):
    with pytest.raises(ValueError):
        line().save(tmp_path / "automate.xyz")
    with pytest.raises(ValueError):
        line().save(tmp_path / "sans_extension")
