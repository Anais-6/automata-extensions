"""Tests des algorithmes n°16 à 22."""

from itertools import product as words_of

import pytest

from automata_extensions.fa import ExtendedDFA, ExtendedGNFA, ExtendedNFA


def words(length=4):
    """Tous les mots sur {a, b} jusqu'à une longueur donnée."""
    for size in range(length + 1):
        for letters in words_of("ab", repeat=size):
            yield "".join(letters)


@pytest.fixture
def dfa():
    """Langage ab* ; q2 est inaccessible."""
    return ExtendedDFA(
        states={"q0", "q1", "q2"},
        input_symbols={"a", "b"},
        transitions={"q0": {"a": "q1"}, "q1": {"b": "q1"}, "q2": {"a": "q1"}},
        initial_state="q0",
        final_states={"q1"},
        allow_partial=True,
    )


@pytest.fixture
def nfa():
    """Langage a ; avec une ε-transition."""
    return ExtendedNFA(
        states={"p", "q", "r"},
        input_symbols={"a", "b"},
        transitions={"p": {"": {"q"}}, "q": {"a": {"r"}}},
        initial_state="p",
        final_states={"r"},
    )


@pytest.fixture
def gnfa():
    """Langage ab."""
    return ExtendedGNFA(
        states={"i", "f"},
        input_symbols={"a", "b"},
        transitions={"i": {"f": "ab"}},
        initial_state="i",
        final_state="f",
    )


def test_trace(dfa, nfa, gnfa):
    assert dfa.trace("ab") == ({"q0"}, {"q1"}, {"q1"})
    assert dfa.trace("b") == ({"q0"}, set())
    assert dfa.trace("") == ({"q0"},)
    assert nfa.trace("a") == ({"p", "q"}, {"r"})
    assert gnfa.trace("ab") == ({"i"}, set(), {"f"})
    with pytest.raises(ValueError):
        dfa.trace("z")


def test_reachable_states(dfa):
    assert dfa.reachable_states("q2") == {"q2", "q1"}
    assert dfa.reachable_states("q1") == {"q1"}
    with pytest.raises(ValueError):
        dfa.reachable_states("zz")


def test_predecessors(dfa):
    assert dfa.predecessors("q1") == {"q0", "q1", "q2"}
    assert dfa.predecessors("q0") == set()


def test_subautomaton(dfa):
    sub = dfa.subautomaton({"q0", "q1"})
    assert sub.states == {"q0", "q1"}
    assert sub.accepts("abb")
    assert len(dfa.states) == 3
    with pytest.raises(ValueError):
        dfa.subautomaton({"q1"})


def test_complete(dfa, nfa, gnfa):
    for automaton in (dfa, nfa):
        assert not automaton.is_complete()
        full = automaton.complete()
        assert full.is_complete()
        assert len(full.states) == len(automaton.states) + 1
        assert full.complete().states == full.states
        for word in words():
            assert full.accepts(word) == automaton.accepts(word)
    with pytest.raises(NotImplementedError):
        gnfa.is_complete()


def test_complement(dfa, nfa, gnfa):
    for automaton in (dfa, nfa, gnfa):
        other = automaton.complement()
        assert isinstance(other, ExtendedDFA)
        for word in words():
            assert other.accepts(word) != automaton.accepts(word)


def test_complement_minified(dfa):
    other = dfa.complement(minify=True)
    for word in words():
        assert other.accepts(word) != dfa.accepts(word)
