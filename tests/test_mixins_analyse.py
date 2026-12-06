"""Tests des algorithmes n°1 à 15."""

import pytest

from automata_extensions.fa import ExtendedDFA, ExtendedGNFA, ExtendedNFA


def make_dfa(transitions, finals, symbols=("a", "b"), initial="q0"):
    """Construire un DFA éventuellement incomplet."""
    return ExtendedDFA(
        states=set(transitions),
        input_symbols=set(symbols),
        transitions=transitions,
        initial_state=initial,
        final_states=set(finals),
        allow_partial=True,
    )


def make_nfa(transitions, states, finals):
    """Construire un NFA sur l'alphabet {a, b}."""
    return ExtendedNFA(
        states=set(states),
        input_symbols={"a", "b"},
        transitions=transitions,
        initial_state="q0",
        final_states=set(finals),
    )


def make_gnfa(labels, inner=("q0",)):
    """Construire un GNFA ; les arêtes absentes valent None."""
    states = {"qi", "qf", *inner}
    return ExtendedGNFA(
        states=states,
        input_symbols={"a", "b"},
        transitions={
            p: {q: labels.get((p, q)) for q in states if q != "qi"}
            for p in states
            if p != "qf"
        },
        initial_state="qi",
        final_state="qf",
    )


@pytest.fixture
def dfa():
    """q3 est un puits, q4 est inaccessible."""
    return make_dfa(
        {
            "q0": {"a": "q1", "b": "q3"},
            "q1": {"a": "q2"},
            "q2": {"a": "q2"},
            "q3": {"a": "q3", "b": "q3"},
            "q4": {"a": "q2"},
        },
        {"q2"},
    )


@pytest.fixture
def single():
    """Automate à un seul état, de langage vide."""
    return make_dfa({"q0": {}}, set())


def test_dfs(dfa, single):
    assert dfa.dfs() == ("q0", "q1", "q2", "q3")
    assert dfa.dfs("q4") == ("q4", "q2")
    assert single.dfs() == ("q0",)


def test_dfs_recursive(dfa, single):
    assert dfa.dfs_recursive() == dfa.dfs()
    assert dfa.dfs_recursive("q4") == ("q4", "q2")
    assert single.dfs_recursive() == ("q0",)


def test_bfs(dfa, single):
    assert dfa.bfs() == ("q0", "q1", "q3", "q2")
    assert single.bfs() == ("q0",)


def test_unknown_state(dfa):
    for method in (dfa.dfs, dfa.bfs, dfa.is_accessible,
                   dfa.is_coaccessible, dfa.has_cycle_from):
        with pytest.raises(ValueError):
            method("zz")


def test_accessible_states(dfa, single):
    assert dfa.accessible_states() == {"q0", "q1", "q2", "q3"}
    assert single.accessible_states() == {"q0"}
    assert dfa.is_accessible("q2")
    assert not dfa.is_accessible("q4")


def test_coaccessible_states(dfa, single):
    assert dfa.coaccessible_states() == {"q0", "q1", "q2", "q4"}
    assert single.coaccessible_states() == frozenset()
    assert dfa.is_coaccessible("q4")
    assert not dfa.is_coaccessible("q3")


def test_useful_states(dfa, single):
    assert dfa.useful_states() == {"q0", "q1", "q2"}
    assert single.useful_states() == frozenset()


def test_trim(dfa):
    trimmed = dfa.trim()
    assert trimmed.states == {"q0", "q1", "q2"}
    assert len(dfa.states) == 5  # immuabilité
    assert isinstance(trimmed, ExtendedDFA)
    for word in ("", "a", "aa", "aaa", "b", "ab"):
        assert trimmed.accepts(word) == dfa.accepts(word)


def test_trim_empty_language():
    empty = make_dfa({"q0": {"a": "q1"}, "q1": {}}, set())
    assert empty.trim().states == {"q0"}
    assert empty.trim().is_trim()


def test_is_trim(dfa, single):
    assert not dfa.is_trim()
    assert dfa.trim().is_trim()
    assert single.is_trim()


def test_strongly_connected_components(single):
    two_cycles = make_dfa(
        {
            "q0": {"a": "q1"},
            "q1": {"a": "q0", "b": "q2"},
            "q2": {"a": "q3"},
            "q3": {"a": "q2"},
        },
        {"q3"},
    )
    assert two_cycles.strongly_connected_components() == {
        frozenset({"q0", "q1"}),
        frozenset({"q2", "q3"}),
    }
    assert single.strongly_connected_components() == {frozenset({"q0"})}


def test_cycles(dfa, single):
    assert dfa.has_cycle()
    assert not single.has_cycle()
    line = make_dfa({"q0": {"a": "q1"}, "q1": {}}, {"q1"})
    assert not line.has_cycle()
    tail = make_dfa({"q0": {"a": "q0", "b": "q1"}, "q1": {}}, {"q1"})
    assert tail.has_cycle_from("q0")
    assert not tail.has_cycle_from("q1")


def test_is_empty(dfa, single):
    assert not dfa.is_empty()
    assert single.is_empty()
    unreachable = make_dfa({"q0": {}, "q1": {}}, {"q1"})
    assert unreachable.is_empty()


def test_is_infinite(dfa, single):
    assert dfa.is_infinite()
    assert single.is_finite()
    # le cycle sur le puits n'est pas utile
    sink = make_dfa(
        {"q0": {"a": "q1", "b": "q2"}, "q1": {}, "q2": {"a": "q2"}},
        {"q1"},
    )
    assert sink.is_finite()


def test_accepts(dfa, single):
    assert dfa.accepts("aa")
    assert dfa.accepts("aaaa")
    assert not dfa.accepts("")
    assert not dfa.accepts("ab")
    assert not dfa.accepts("z")
    assert not single.accepts("")


def test_nfa_with_epsilon():
    nfa = make_nfa(
        {"q0": {"": {"q1"}}, "q1": {"": {"q0"}, "a": {"q2"}}},
        {"q0", "q1", "q2", "q3"},
        {"q2"},
    )
    assert nfa.accessible_states() == {"q0", "q1", "q2"}
    assert nfa.coaccessible_states() == {"q0", "q1", "q2"}
    assert nfa.has_cycle()
    assert nfa.is_finite()  # seul un ε-cycle existe
    assert nfa.accepts("a")
    assert not nfa.accepts("")
    assert not nfa.accepts("aa")
    assert nfa.trim().states == {"q0", "q1", "q2"}


def test_nfa_infinite():
    nfa = make_nfa(
        {"q0": {"a": {"q0", "q1"}}}, {"q0", "q1"}, {"q1"}
    )
    assert nfa.is_infinite()
    assert nfa.accepts("aaa")


def test_gnfa_analysis():
    gnfa = make_gnfa(
        {("qi", "q0"): "", ("q0", "q0"): "a", ("q0", "qf"): "b"},
        inner=("q0", "q1"),
    )
    assert gnfa.useful_states() == {"qi", "q0", "qf"}
    assert gnfa.trim().states == {"qi", "q0", "qf"}
    assert gnfa.trim().is_trim()
    assert gnfa.is_infinite()
    assert gnfa.accepts("b")
    assert gnfa.accepts("aab")
    assert not gnfa.accepts("a")


def test_gnfa_regex_labels():
    finite = make_gnfa({("qi", "qf"): "ab|b"})
    assert finite.is_finite()
    assert finite.accepts("ab")
    assert finite.accepts("b")
    assert not finite.accepts("a")
    starred = make_gnfa({("qi", "qf"): "a*"})
    assert starred.is_infinite()
    assert starred.accepts("")
    assert starred.accepts("aaa")


def test_gnfa_empty_language():
    gnfa = make_gnfa({})
    assert gnfa.is_empty()
    assert gnfa.trim().states == {"qi", "qf"}
    assert gnfa.trim().is_trim()
