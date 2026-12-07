"""Tranche 4d : n°40 (export DOT) et n°41 (SVG, PDF, TikZ), 15+ tests."""

import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

from automata_samples import (
    chain, dfa, diamond, eps, even, gn, gnfa, line, loop, messy, nfa,
    nondet, random_automata, single, single_final, twin,
)
from automata_extensions.fa.mixins import visualisation
from automata_extensions.fa.mixins.visualisation import (
    GraphvizNotFoundError,
)

SAMPLES = [line, loop, single, single_final, messy, even, twin, diamond,
           eps, nondet, gn]
SVG = "{http://www.w3.org/2000/svg}"

needs_graphviz = pytest.mark.skipif(
    visualisation._find_dot() is None, reason="Graphviz (dot) absent"
)
needs_latex = pytest.mark.skipif(
    shutil.which("pdflatex") is None, reason="pdflatex absent"
)


def snapshot(machine):
    return (
        set(machine.states),
        repr(sorted(machine._edges(), key=repr)),
        machine.initial_state,
        set(machine._finals()),
    )


@pytest.fixture
def no_graphviz(monkeypatch):
    monkeypatch.setattr(visualisation, "_find_dot", lambda: None)


def parse(svg):
    return ET.fromstring(svg.encode("utf-8"))


def circles(root, kind):
    return [c for c in root.iter(SVG + "circle")
            if c.get("class") == kind]


def distinct_pairs(machine):
    return {(p, q) for p, _, q in machine._edges()}


# ---------------------------------------------------------------------------
# 40. dot
# ---------------------------------------------------------------------------

def test_40_header_and_footer():
    source = line().dot()
    assert source.startswith("digraph automaton {")
    assert source.endswith("}")


def test_40_default_rankdir_is_lr():
    assert "rankdir=LR;" in line().dot()


@pytest.mark.parametrize("rankdir", ["LR", "RL", "TB", "BT"])
def test_40_rankdir_values(rankdir):
    assert f"rankdir={rankdir};" in line().dot(rankdir=rankdir)


def test_40_invalid_rankdir_raises():
    with pytest.raises(ValueError):
        line().dot(rankdir="XX")


def test_40_one_node_line_per_state():
    for make in SAMPLES:
        machine = make()
        nodes = re.findall(r'^  "[^"]*" \[shape=', machine.dot(), re.M)
        assert len(nodes) == len(machine.states)


def test_40_final_states_are_double_circles():
    for make in SAMPLES:
        machine = make()
        source = machine.dot()
        assert source.count("shape=doublecircle") == len(machine._finals())


def test_40_initial_arrow():
    assert '__start -> "0";' in line().dot()
    assert '__start [shape=point, label=""];' in line().dot()


def test_40_labels_of_parallel_transitions_are_grouped_and_sorted():
    machine = dfa({"0": {"b": "1", "a": "1"}, "1": {}}, {"1"})
    assert '"0" -> "1" [label="a, b"];' in machine.dot()


def test_40_epsilon_label():
    assert '[label="ε"]' in eps().dot()


def test_40_one_edge_line_per_pair_of_states():
    for make in SAMPLES:
        machine = make()
        edges = re.findall(r'^  "[^"]*" -> "', machine.dot(), re.M)
        assert len(edges) == len(distinct_pairs(machine))


def test_40_highlight_set():
    source = line().dot(highlight={"0", "2"})
    assert source.count('fillcolor="lightyellow"') == 2


def test_40_highlight_single_state():
    assert line().dot(highlight="1").count("lightyellow") == 1


def test_40_highlight_empty_by_default():
    assert "lightyellow" not in line().dot()


def test_40_highlight_unknown_state_raises():
    with pytest.raises(ValueError):
        line().dot(highlight={"zzz"})


def test_40_quotes_are_escaped():
    machine = dfa({'a"b': {"a": 'a"b'}}, {'a"b'}, initial='a"b')
    assert '"a\\"b"' in machine.dot()


def test_40_backslash_is_escaped():
    machine = dfa({"a\\b": {"a": "a\\b"}}, {"a\\b"}, initial="a\\b")
    assert '"a\\\\b"' in machine.dot()


def test_40_start_node_never_collides_with_a_state():
    machine = dfa({"__start": {"a": "__start"}}, {"__start"},
                  initial="__start")
    source = machine.dot()
    assert '__start_ [shape=point' in source
    assert '__start_ -> "__start";' in source


def test_40_set_states_are_written_as_sets():
    source = nondet().determinize().dot()
    assert '"{0, 1}"' in source and '"∅"' in source


def test_40_natural_order_of_state_names():
    names = [f"q{i}" for i in (10, 2, 1)]
    machine = dfa({q: {"a": q} for q in names}, {"q1"}, initial="q1")
    source = machine.dot()
    assert source.index('"q1" [') < source.index('"q2" [') < \
        source.index('"q10" [')


def test_40_gnfa_labels():
    source = gn().dot()
    assert 'label="ab*"' not in source  # arêtes élémentaires
    assert '"i" -> "m" [label="a"];' in source
    assert '"m" -> "f" [label="ε"];' in source


def test_40_gnfa_regex_label_is_kept():
    source = gnfa({("i", "f"): "a|b*"}).dot()
    assert 'label="a|b*"' in source


def test_40_no_transition_automaton():
    source = single().dot()
    assert source.count("->") == 1  # seulement la flèche initiale


def test_40_is_deterministic_and_pure():
    for make in SAMPLES:
        machine = make()
        before = snapshot(machine)
        assert machine.dot() == machine.dot()
        assert snapshot(machine) == before


def test_40_all_samples_are_distinct_texts():
    assert len({make().dot() for make in (line, loop, even, twin)}) == 4


def run_dot(source, fmt="svg"):
    return subprocess.run(
        [visualisation._find_dot(), f"-T{fmt}"],
        input=source.encode("utf-8"), capture_output=True,
    )


@needs_graphviz
@pytest.mark.parametrize("make", SAMPLES)
def test_40_graphviz_accepts_the_source(make):
    result = run_dot(make().dot())
    assert result.returncode == 0, result.stderr.decode()


@needs_graphviz
def test_40_graphviz_draws_every_state():
    for make in SAMPLES:
        machine = make()
        svg = run_dot(machine.dot()).stdout.decode()
        assert svg.count('class="node"') == len(machine.states) + 1


@needs_graphviz
def test_40_graphviz_accepts_random_automata():
    for machine in random_automata(40):
        assert run_dot(machine.dot()).returncode == 0


@needs_graphviz
def test_40_graphviz_accepts_determinized_set_names():
    for machine in random_automata(30):
        assert run_dot(machine.determinize().dot()).returncode == 0


# ---------------------------------------------------------------------------
# 41. SVG natif
# ---------------------------------------------------------------------------

def test_41_native_svg_is_well_formed():
    for make in SAMPLES:
        assert parse(make().svg(engine="native")).tag == SVG + "svg"


def test_41_native_svg_has_viewbox_and_size():
    root = parse(line().svg(engine="native"))
    assert root.get("viewBox") and root.get("width") and root.get("height")


def test_41_one_circle_per_state_and_one_inner_per_final():
    for make in SAMPLES:
        machine = make()
        root = parse(machine.svg(engine="native"))
        assert len(circles(root, "state")) == len(machine.states)
        assert len(circles(root, "final")) == len(machine._finals())


def test_41_state_names_are_written():
    machine = twin()
    root = parse(machine.svg(engine="native"))
    names = {t.text for t in root.iter(SVG + "text")
             if t.get("class") == "name"}
    assert names == set(machine.states)


def test_41_edge_labels_are_written():
    root = parse(line().svg(engine="native"))
    labels = sorted(t.text for t in root.iter(SVG + "text")
                    if t.get("class") == "label")
    assert labels == ["a", "b"]


def test_41_grouped_labels():
    machine = dfa({"0": {"a": "1", "b": "1"}, "1": {}}, {"1"})
    root = parse(machine.svg(engine="native"))
    labels = [t.text for t in root.iter(SVG + "text")
              if t.get("class") == "label"]
    assert labels == ["a, b"]


def test_41_one_path_per_pair_of_states():
    for make in SAMPLES:
        machine = make()
        root = parse(machine.svg(engine="native"))
        paths = [p for p in root.iter(SVG + "path")
                 if p.get("class") == "edge"]
        assert len(paths) == len(distinct_pairs(machine))


def test_41_exactly_one_start_arrow():
    for make in SAMPLES:
        root = parse(make().svg(engine="native"))
        starts = [e for e in root.iter(SVG + "line")
                  if e.get("class") == "start"]
        assert len(starts) == 1


def test_41_highlight_colors_exactly_the_chosen_states():
    machine = twin()
    svg = machine.svg(engine="native", highlight={"1", "2"})
    root = parse(svg)
    filled = [c for c in circles(root, "state")
              if c.get("fill") == "#ffffe0"]
    assert len(filled) == 2


def test_41_highlight_unknown_state_raises():
    with pytest.raises(ValueError):
        line().svg(engine="native", highlight={"zzz"})


def test_41_special_characters_are_escaped():
    machine = dfa({"a<b&c": {"a": "a<b&c"}}, {"a<b&c"}, initial="a<b&c")
    root = parse(machine.svg(engine="native"))
    names = [t.text for t in root.iter(SVG + "text")
             if t.get("class") == "name"]
    assert names == ["a<b&c"]


def test_41_gnfa_native_svg():
    root = parse(gn().svg(engine="native"))
    assert len(circles(root, "state")) == 4
    assert len(circles(root, "final")) == 1


def test_41_gnfa_regex_label_escaped():
    machine = gnfa({("i", "f"): "a|b"})
    labels = [t.text for t in parse(machine.svg(engine="native"))
              .iter(SVG + "text") if t.get("class") == "label"]
    assert labels == ["a|b"]


def test_41_every_circle_is_inside_the_canvas():
    for machine in random_automata(60):
        root = parse(machine.svg(engine="native"))
        width, height = float(root.get("width")), float(root.get("height"))
        for c in circles(root, "state"):
            x, y, r = (float(c.get(k)) for k in ("cx", "cy", "r"))
            assert r <= x <= width - r and r <= y <= height - r


def test_41_circles_never_overlap():
    for machine in random_automata(60):
        cs = circles(parse(machine.svg(engine="native")), "state")
        for i, first in enumerate(cs):
            for second in cs[i + 1:]:
                gap = ((float(first.get("cx")) - float(second.get("cx")))
                       ** 2 + (float(first.get("cy"))
                               - float(second.get("cy"))) ** 2) ** .5
                assert gap >= 2 * float(first.get("r"))


def test_41_long_names_get_larger_circles():
    small = dfa({"0": {}}, set())
    big = dfa({"a-very-long-state-name": {}}, set(),
              initial="a-very-long-state-name")
    r_small = float(circles(parse(small.svg(engine="native")),
                            "state")[0].get("r"))
    r_big = float(circles(parse(big.svg(engine="native")),
                          "state")[0].get("r"))
    assert r_big > r_small


def test_41_long_chain():
    machine = chain(30)
    root = parse(machine.svg(engine="native"))
    assert len(circles(root, "state")) == 30


def test_41_set_states_native():
    machine = nondet().determinize()
    root = parse(machine.svg(engine="native"))
    names = {t.text for t in root.iter(SVG + "text")
             if t.get("class") == "name"}
    assert names == {"{0}", "{0, 1}", "∅"}


def test_41_native_svg_is_deterministic_and_pure():
    for make in SAMPLES:
        machine = make()
        before = snapshot(machine)
        assert machine.svg(engine="native") == machine.svg(engine="native")
        assert snapshot(machine) == before


def test_41_native_svg_for_random_automata_is_well_formed():
    for machine in random_automata(80):
        parse(machine.svg(engine="native"))


def bend(path):
    """Distance entre le point de contrôle et la corde de l'arête."""
    numbers = [float(x) for x in re.findall(r"-?\d+\.?\d*", path)]
    (sx, sy, cx, cy, ex, ey) = numbers
    length = ((ex - sx) ** 2 + (ey - sy) ** 2) ** .5
    return abs((ex - sx) * (sy - cy) - (sx - cx) * (ey - sy)) / length


def test_41_mutual_edges_are_bent_and_others_straight():
    root = parse(twin().svg(engine="native"))
    bends = sorted(
        round(bend(p.get("d")))
        for p in root.iter(SVG + "path") if p.get("class") == "edge"
    )
    assert bends[0] == 0 and all(b > 30 for b in bends[1:])
    assert len(bends) == 5


def test_41_loop_edges_use_cubic_curves():
    root = parse(loop().svg(engine="native"))
    paths = [p for p in root.iter(SVG + "path") if p.get("class") == "edge"]
    assert len(paths) == 1 and " C" in paths[0].get("d")


def test_41_svg_writes_file(tmp_path):
    target = tmp_path / "automate.svg"
    text = line().svg(str(target), engine="native")
    assert target.read_text(encoding="utf-8") == text


def test_41_invalid_engine():
    with pytest.raises(ValueError):
        line().svg(engine="magic")


def test_41_auto_engine_falls_back_to_native(no_graphviz):
    root = parse(line().svg())
    assert len(circles(root, "state")) == 3


def test_41_graphviz_engine_requires_dot(no_graphviz):
    with pytest.raises(GraphvizNotFoundError):
        line().svg(engine="graphviz")


def test_41_missing_graphviz_error_is_a_runtime_error(no_graphviz):
    with pytest.raises(RuntimeError):
        line().pdf()
    with pytest.raises(GraphvizNotFoundError):
        line().png()


def test_41_missing_graphviz_message_explains_install(no_graphviz):
    with pytest.raises(GraphvizNotFoundError, match="Graphviz"):
        line().render("pdf")


@pytest.mark.skipif(shutil.which("rsvg-convert") is None,
                    reason="rsvg-convert absent")
def test_41_native_svg_renders_with_a_real_svg_engine(tmp_path):
    for make in SAMPLES:
        target = tmp_path / "x.svg"
        make().svg(str(target), engine="native")
        done = subprocess.run(["rsvg-convert", str(target), "-o",
                               str(tmp_path / "x.png")],
                              capture_output=True)
        assert done.returncode == 0, done.stderr.decode()


# ---------------------------------------------------------------------------
# 41. Graphviz : svg, pdf, png
# ---------------------------------------------------------------------------

def test_41_render_rejects_unknown_format():
    with pytest.raises(ValueError):
        line().render("exe")


@needs_graphviz
def test_41_graphviz_svg():
    assert "<svg" in line().svg(engine="graphviz")


@needs_graphviz
def test_41_auto_engine_uses_graphviz():
    assert "Generated by graphviz" in line().svg()


@needs_graphviz
def test_41_graphviz_svg_highlight():
    assert "lightyellow" in line().svg(engine="graphviz", highlight={"1"})


@needs_graphviz
def test_41_pdf_bytes():
    assert line().pdf().startswith(b"%PDF")


@needs_graphviz
def test_41_png_bytes():
    assert line().png().startswith(b"\x89PNG")


@needs_graphviz
@pytest.mark.parametrize("fmt, magic", [("pdf", b"%PDF"),
                                         ("png", b"\x89PNG"),
                                         ("ps", b"%!PS"),
                                         ("jpg", b"\xff\xd8")])
def test_41_render_formats(fmt, magic):
    assert line().render(fmt).startswith(magic)


@needs_graphviz
def test_41_render_is_case_insensitive():
    assert line().render("PDF").startswith(b"%PDF")


@needs_graphviz
def test_41_render_writes_file(tmp_path):
    target = tmp_path / "a.pdf"
    data = line().render("pdf", str(target))
    assert target.read_bytes() == data


@needs_graphviz
def test_41_pdf_png_write_files(tmp_path):
    line().pdf(str(tmp_path / "a.pdf"))
    line().png(str(tmp_path / "a.png"))
    assert (tmp_path / "a.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "a.png").read_bytes().startswith(b"\x89PNG")


@needs_graphviz
def test_41_every_sample_renders_to_pdf():
    for make in SAMPLES:
        assert make().pdf().startswith(b"%PDF")


@needs_graphviz
def test_41_rankdir_is_forwarded():
    assert line().render("svg", rankdir="TB") != line().render("svg")


def test_41_render_passes_the_dot_source(monkeypatch):
    calls = {}

    def fake_run(command, **kwargs):
        calls["command"], calls["input"] = command, kwargs["input"]
        return subprocess.CompletedProcess(command, 0, b"DATA", b"")

    monkeypatch.setattr(visualisation, "_find_dot", lambda: "/x/dot")
    monkeypatch.setattr(visualisation.subprocess, "run", fake_run)
    assert line().render("pdf", highlight={"1"}, rankdir="TB") == b"DATA"
    assert calls["command"] == ["/x/dot", "-Tpdf"]
    assert calls["input"].decode() == line().dot({"1"}, "TB")


def test_41_graphviz_failure_is_reported(monkeypatch):
    def failing(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, b"", b"boom")

    monkeypatch.setattr(visualisation, "_find_dot", lambda: "/x/dot")
    monkeypatch.setattr(visualisation.subprocess, "run", failing)
    with pytest.raises(RuntimeError, match="boom"):
        line().render("svg")


def test_41_graph_object(monkeypatch):
    graphviz = pytest.importorskip("graphviz")
    assert line().graph().source.strip() == line().dot()
    assert graphviz is not None


def test_41_graph_without_python_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "graphviz", None)
    with pytest.raises(ImportError, match="graphviz"):
        line().graph()


# ---------------------------------------------------------------------------
# 41. TikZ et LaTeX
# ---------------------------------------------------------------------------

def test_41_tikz_environment():
    text = line().tikz()
    assert text.startswith("\\begin{tikzpicture}")
    assert text.endswith("\\end{tikzpicture}")


def test_41_one_node_per_state():
    for make in SAMPLES:
        machine = make()
        assert make().tikz().count("\\node[") == len(machine.states)


def test_41_initial_and_accepting_options():
    for make in SAMPLES:
        machine = make()
        text = machine.tikz()
        assert text.count("initial") == 1
        assert text.count("accepting") == len(machine._finals())


def test_41_one_edge_per_pair_of_states():
    for make in SAMPLES:
        machine = make()
        assert machine.tikz().count(" edge") == len(distinct_pairs(machine))


def test_41_loops_and_bends():
    text = twin().tikz()
    assert text.count("[bend left]") == 4
    assert "[loop above]" in loop().tikz()


def test_41_epsilon_label():
    assert "$\\varepsilon$" in eps().tikz()


def test_41_gnfa_labels_in_math_mode():
    assert "$ab^{*}$" in gnfa({("i", "f"): "ab*"}).tikz()
    assert "$a\\mid{}b$" in gnfa({("i", "f"): "a|b"}).tikz()


def test_41_special_characters_in_names_are_escaped():
    machine = dfa({"a_b": {"a": "a_b"}}, {"a_b"}, initial="a_b")
    assert "{a\\_b}" in machine.tikz()


def test_41_set_states_in_tikz():
    text = nondet().determinize().tikz()
    assert "\\{0, 1\\}" in text and "$\\emptyset$" in text


def test_41_no_negative_zero_coordinate():
    for make in SAMPLES:
        assert "-0" not in make().tikz().replace("-0.", "")


def test_41_coordinates_follow_layers():
    text = line().tikz()
    assert "at (0,0)" in text and "at (3,0)" in text and "at (6,0)" in text


def test_41_no_path_without_transition():
    assert "\\path" not in single().tikz()


def test_41_tikz_is_deterministic_and_pure():
    for make in SAMPLES:
        machine = make()
        before = snapshot(machine)
        assert machine.tikz() == machine.tikz()
        assert snapshot(machine) == before


def test_41_latex_document():
    text = line().latex()
    assert text.startswith("\\documentclass[tikz,border=5pt]{standalone}")
    assert "\\usetikzlibrary{automata,positioning}" in text
    assert line().tikz() in text
    assert text.rstrip().endswith("\\end{document}")


@needs_latex
@pytest.mark.parametrize("make", [line, twin, eps, nondet, gn])
def test_41_latex_compiles(tmp_path, make):
    target = tmp_path / "doc.tex"
    target.write_text(make().latex(), encoding="utf-8")
    done = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
         target.name],
        cwd=tmp_path, capture_output=True,
    )
    assert done.returncode == 0, done.stdout.decode()[-600:]
    assert (tmp_path / "doc.pdf").exists()


@needs_latex
def test_41_latex_compiles_determinized(tmp_path):
    target = tmp_path / "doc.tex"
    target.write_text(nondet().determinize().latex(), encoding="utf-8")
    done = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
         target.name],
        cwd=tmp_path, capture_output=True,
    )
    assert done.returncode == 0, done.stdout.decode()[-600:]


# ---------------------------------------------------------------------------
# 41. save
# ---------------------------------------------------------------------------

def test_41_save_dot(tmp_path):
    path = tmp_path / "a.dot"
    line().save(str(path))
    assert path.read_text(encoding="utf-8") == line().dot()


def test_41_save_tex(tmp_path):
    path = tmp_path / "a.tex"
    line().save(str(path))
    assert path.read_text(encoding="utf-8") == line().latex()


def test_41_save_svg_without_graphviz(tmp_path, no_graphviz):
    path = tmp_path / "a.svg"
    line().save(str(path))
    parse(path.read_text(encoding="utf-8"))


def test_41_save_extension_is_case_insensitive(tmp_path):
    path = tmp_path / "a.DOT"
    line().save(str(path))
    assert path.read_text(encoding="utf-8") == line().dot()


@needs_graphviz
def test_41_save_pdf_and_png(tmp_path):
    line().save(str(tmp_path / "a.pdf"))
    line().save(str(tmp_path / "a.png"))
    assert (tmp_path / "a.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "a.png").read_bytes().startswith(b"\x89PNG")


def test_41_save_unknown_extension(tmp_path):
    with pytest.raises(ValueError):
        line().save(str(tmp_path / "a.xyz"))


def test_41_save_without_extension(tmp_path):
    with pytest.raises(ValueError):
        line().save(str(tmp_path / "noext"))


# ---------------------------------------------------------------------------
# Animation
# ---------------------------------------------------------------------------

def frames(page):
    return page.count('<div class="frame"')


def test_41_animate_one_frame_per_step(no_graphviz):
    assert frames(line().animate("ab")) == 3
    assert frames(line().animate("")) == 1


def test_41_animate_verdicts(no_graphviz):
    assert "accepté" in line().animate("ab")
    assert "rejeté" in line().animate("a")
    assert "rejeté" in line().animate("abb")


def test_41_animate_highlights_active_states(no_graphviz):
    page = line().animate("ab")
    parts = page.split('<div class="frame"')[1:]
    assert [part.count("#ffffe0") for part in parts] == [1, 1, 1]


def test_41_animate_active_states_for_nondeterminism(no_graphviz):
    page = nondet().animate("a")
    last = page.split('<div class="frame"')[-1]
    assert last.count("#ffffe0") == 2


def test_41_animate_epsilon_closure_in_first_frame(no_graphviz):
    page = eps().animate("a")
    first = page.split('<div class="frame"')[1]
    assert first.count("#ffffe0") == 2


def test_41_animate_symbol_outside_alphabet(no_graphviz):
    page = line().animate("z")
    assert "rejeté" in page and "∅" in page


def test_41_animate_escapes_the_word(no_graphviz):
    page = line().animate("<b>")
    assert "<b>" not in page.split("<h3>")[1].split("</h3>")[0]


def test_41_animate_empty_word_title(no_graphviz):
    assert "<h3>Mot : ε</h3>" in loop().animate("")


def test_41_animate_writes_file(tmp_path, no_graphviz):
    target = tmp_path / "a.html"
    page = line().animate("ab", str(target))
    assert target.read_text(encoding="utf-8") == page


def test_41_animate_gnfa(no_graphviz):
    page = gn().animate("abb")
    assert "accepté" in page and frames(page) == 4


def test_41_animate_accepts_a_list_of_symbols(no_graphviz):
    assert frames(line().animate(["a", "b"])) == 3


def test_41_animate_is_a_complete_page(no_graphviz):
    page = line().animate("a")
    assert page.startswith("<!DOCTYPE html>")
    assert page.endswith("</html>")
    assert "function move" in page


def test_41_animate_does_not_modify(no_graphviz):
    machine = eps()
    before = snapshot(machine)
    machine.animate("aa")
    assert snapshot(machine) == before


@needs_graphviz
def test_41_animate_with_graphviz_frames():
    page = line().animate("ab")
    assert frames(page) == 3 and "lightyellow" in page


# ---------------------------------------------------------------------------
# Cas ciblés (mise en page, échappements, légendes)
# ---------------------------------------------------------------------------

def test_41_special_symbols_in_edge_labels_are_escaped():
    machine = dfa({"0": {"<": "0", "&": "0"}}, {"0"}, symbols="<&")
    root = parse(machine.svg(engine="native"))
    labels = [t.text for t in root.iter(SVG + "text")
              if t.get("class") == "label"]
    assert labels == ["&, <"]


def test_41_edge_that_would_cross_a_state_is_curved():
    # Le retour 2 -> 0 passerait par le centre de l'état 1 (même ligne).
    machine = dfa({"0": {"a": "1"}, "1": {"a": "2"}, "2": {"b": "0"}},
                  {"2"})
    root = parse(machine.svg(engine="native"))
    paths = [p.get("d") for p in root.iter(SVG + "path")
             if p.get("class") == "edge"]
    bends = sorted(round(bend(d)) for d in paths)
    assert bends[0] == 0 and bends[-1] > 0 and len(bends) == 3


def test_41_loop_goes_below_when_neighbours_are_above():
    root = parse(nondet().determinize().svg(engine="native"))
    sink = next(c for c in circles(root, "state")
                if float(c.get("cy")) == max(
                    float(x.get("cy")) for x in circles(root, "state")))
    loops = [p.get("d") for p in root.iter(SVG + "path")
             if p.get("class") == "edge" and " C" in p.get("d")]
    below = [d for d in loops
             if float(re.findall(r"C[\d.]+,([\d.]+)", d)[0])
             > float(sink.get("cy"))]
    assert len(loops) == 2 and len(below) == 1


def test_41_loop_goes_above_when_neighbours_are_not_above():
    root = parse(loop().svg(engine="native"))
    circle = circles(root, "state")[0]
    path = next(p.get("d") for p in root.iter(SVG + "path")
                if p.get("class") == "edge")
    assert float(re.findall(r"C[\d.]+,(-?[\d.]+)", path)[0]) < \
        float(circle.get("cy"))


def test_41_animate_captions(no_graphviz):
    page = line().animate("ab")
    assert "initial : 0" in page
    assert "lu a : 1" in page
    assert "lu b : 2 → accepté" in page

