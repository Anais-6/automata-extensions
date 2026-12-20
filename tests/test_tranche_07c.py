"""Tranche 7c : dessin SVG d'un arbre de dérivation."""

import shutil
import subprocess

import pytest

from automata_extensions import ContextFreeGrammar
from automata_extensions.fa.mixins import visualisation
from automata_extensions.fa.mixins.visualisation import GraphvizNotFoundError

needs_dot = pytest.mark.skipif(
    visualisation._find_dot() is None and shutil.which("dot") is None,
    reason="Graphviz absent",
)


def tree():
    return ContextFreeGrammar.from_text("S -> aSb | ε").parse("aabb")


@needs_dot
def test_svg_is_an_svg_document_with_all_labels():
    text = tree().svg()
    assert "<svg" in text and text.rstrip().endswith("</svg>")
    for label in ("S", "a", "b", "ε"):
        assert f">{label}</text>" in text


@needs_dot
def test_svg_writes_the_file(tmp_path):
    target = tmp_path / "arbre.svg"
    text = tree().svg(str(target))
    assert target.read_text(encoding="utf-8") == text
    other = tmp_path / "autre.svg"
    tree().svg(other)
    assert other.read_text(encoding="utf-8") == text


@needs_dot
def test_svg_has_one_node_per_tree_node():
    arbre = tree()
    assert arbre.svg().count('class="node"') == arbre.size()


def test_svg_without_graphviz_raises(monkeypatch):
    monkeypatch.setattr(visualisation, "_find_dot", lambda: None)
    with pytest.raises(GraphvizNotFoundError):
        tree().svg()
    with pytest.raises(RuntimeError):
        tree().svg()


def test_svg_reports_graphviz_failure(monkeypatch):
    def fake_run(command, **options):
        assert command == ["faux_dot", "-Tsvg"]
        assert options["input"].startswith(b"digraph")
        return subprocess.CompletedProcess(command, 2, b"", b"boom")

    monkeypatch.setattr(visualisation, "_find_dot", lambda: "faux_dot")
    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="boom"):
        tree().svg()


def test_svg_uses_the_dot_found_by_the_library(monkeypatch):
    seen = []

    def fake_run(command, **options):
        seen.append(command[0])
        return subprocess.CompletedProcess(command, 0, b"<svg/>", b"")

    monkeypatch.setattr(visualisation, "_find_dot", lambda: "C:/chemin/dot")
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert tree().svg() == "<svg/>"
    assert seen == ["C:/chemin/dot"]


def test_svg_normalizes_windows_line_endings(monkeypatch, tmp_path):
    def fake_run(command, **options):
        return subprocess.CompletedProcess(
            command, 0, b"<svg>\r\n</svg>\r\n", b"")

    monkeypatch.setattr(visualisation, "_find_dot", lambda: "dot")
    monkeypatch.setattr(subprocess, "run", fake_run)
    target = tmp_path / "arbre.svg"
    assert tree().svg(str(target)) == "<svg>\n</svg>\n"
    assert target.read_bytes() == b"<svg>\n</svg>\n"
