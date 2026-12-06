import shutil

import pytest

needs_dot = pytest.mark.skipif(shutil.which('dot') is None, reason='Graphviz not installed')


def test_dot_content(chain_dfa):
    source = chain_dfa.dot()
    assert source.startswith('digraph automaton {')
    assert 'doublecircle' in source
    assert '"q0" -> "q1" [label="a"];' in source
    assert '__start -> "q0";' in source


def test_dot_epsilon_and_grouping(eps_nfa):
    source = eps_nfa.dot()
    assert 'label="ε"' in source


def test_dot_highlight(chain_dfa):
    assert 'lightyellow' in chain_dfa.dot(highlight={'q1'})


def test_tikz(chain_dfa, ends_ab_nfa):
    tikz = chain_dfa.tikz()
    assert tikz.startswith('\\begin{tikzpicture}')
    assert tikz.rstrip().endswith('\\end{tikzpicture}')
    assert 'accepting' in tikz
    assert 'initial' in tikz
    assert 'loop above' in tikz
    assert ends_ab_nfa.tikz().count('\\node') == 3


def test_tikz_gnfa_labels(ends_ab_nfa):
    tikz = ends_ab_nfa.to_gnfa().tikz()
    assert '\\varepsilon' in tikz


def test_latex_document(chain_dfa):
    document = chain_dfa.latex()
    assert '\\documentclass' in document
    assert '\\usetikzlibrary{automata,positioning}' in document
    assert document.rstrip().endswith('\\end{document}')


def test_save_dot_and_tex(chain_dfa, tmp_path):
    chain_dfa.save(str(tmp_path / 'a.dot'))
    chain_dfa.save(str(tmp_path / 'a.tex'))
    assert (tmp_path / 'a.dot').read_text(encoding='utf-8').startswith('digraph')
    assert '\\begin{document}' in (tmp_path / 'a.tex').read_text(encoding='utf-8')


@needs_dot
def test_svg_pdf_png(chain_dfa, tmp_path):
    assert '<svg' in chain_dfa.svg()
    assert chain_dfa.pdf().startswith(b'%PDF')
    assert chain_dfa.png().startswith(b'\x89PNG')
    chain_dfa.save(str(tmp_path / 'a.svg'))
    assert (tmp_path / 'a.svg').exists()


@needs_dot
def test_animate(chain_dfa, tmp_path):
    page = chain_dfa.animate('ab', str(tmp_path / 'anim.html'))
    assert page.count('class="frame"') == 3
    assert 'accept' in page
    assert (tmp_path / 'anim.html').exists()


@needs_dot
def test_parse_tree_svg():
    from automata_extensions import ContextFreeGrammar

    tree = ContextFreeGrammar.from_text('S -> aSb | ε').parse('aabb')
    assert '<svg' in tree.to_svg()


def test_missing_graphviz(monkeypatch, chain_dfa):
    monkeypatch.setattr(shutil, 'which', lambda name: None)
    with pytest.raises(RuntimeError):
        chain_dfa.svg()
