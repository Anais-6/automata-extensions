"""Tests des algorithmes n°23 à 30."""

from itertools import product as words_of

import pytest

from automata_extensions.fa import ExtendedDFA, ExtendedGNFA, ExtendedNFA


def words(length=4):
    """Tous les mots sur {a, b} jusqu'à une longueur donnée."""
    for size in range(length + 1):
        for letters in words_of("ab", repeat=size):
            yield "".join(letters)


def make_dfa(transitions, finals, initial="0"):
    """Construire un DFA éventuellement incomplet sur {a, b}."""
    return ExtendedDFA(
        states=set(transitions),
        input_symbols={"a", "b"},
        transitions=transitions,
        initial_state=initial,
        final_states=set(finals),
        allow_partial=True,
    )


@pytest.fixture
def all_a():
    """Langage a*."""
    return make_dfa({"0": {"a": "0"}}, {"0"})


@pytest.fixture
def even_a():
    """Langage (aa)*."""
    return make_dfa({"0": {"a": "1"}, "1": {"a": "0"}}, {"0"})


@pytest.fixture
def nfa_a():
    """NFA reconnaissant a*."""
    return ExtendedNFA(
        states={"x", "y"},
        input_symbols={"a", "b"},
        transitions={"x": {"": {"y"}}, "y": {"a": {"x"}}},
        initial_state="x",
        final_states={"y"},
    )


def gnfa_of(regex):
    """GNFA à une seule étiquette."""
    return ExtendedGNFA(
        states={"i", "f"},
        input_symbols={"a", "b"},
        transitions={"i": {"f": regex}},
        initial_state="i",
        final_state="f",
    )


def test_product(all_a, even_a, nfa_a):
    for left, right in ((all_a, even_a), (nfa_a, even_a), (nfa_a, nfa_a)):
        both = left.product(right)
        for word in words():
            assert both.accepts(word) == (
                left.accepts(word) and right.accepts(word)
            )
    assert isinstance(all_a.product(even_a), ExtendedDFA)


def test_language_subset(all_a, even_a, nfa_a):
    assert even_a.language_subset(all_a)
    assert not all_a.language_subset(even_a)
    assert even_a.language_subset(nfa_a)
    assert gnfa_of("aa").language_subset(even_a)


def test_language_equals(all_a, even_a, nfa_a):
    assert all_a.language_equals(nfa_a)
    assert gnfa_of("a*").language_equals(all_a)
    assert not all_a.language_equals(even_a)


def test_disjoint_and_counterexample(all_a, even_a, nfa_a):
    assert gnfa_of("b").language_disjoint(all_a)
    assert not all_a.language_disjoint(even_a)
    assert all_a.distinguishing_word(even_a) == "a"
    assert all_a.distinguishing_word(nfa_a) is None


def test_isomorphism(even_a, all_a):
    renamed = make_dfa(
        {"s": {"a": "t"}, "t": {"a": "s"}}, {"s"}, initial="s"
    )
    wrong_final = make_dfa({"0": {"a": "1"}, "1": {"a": "0"}}, {"1"})
    assert even_a.is_isomorphic(renamed)
    assert not even_a.is_isomorphic(wrong_final)
    assert not even_a.is_isomorphic(all_a)


def test_is_prefix_closed(all_a, even_a, nfa_a):
    assert all_a.is_prefix_closed()
    assert nfa_a.is_prefix_closed()
    assert not even_a.is_prefix_closed()
    assert not gnfa_of("ab").is_prefix_closed()
    assert make_dfa({"0": {}}, set()).is_prefix_closed()


def test_prefix_closed_sublanguage(even_a, nfa_a):
    for automaton in (even_a, nfa_a, gnfa_of("(ab)*|a"), gnfa_of("ab")):
        result = automaton.prefix_closed_sublanguage()
        assert result.is_prefix_closed()
        for word in words():
            expected = all(
                automaton.accepts(word[:i]) for i in range(len(word) + 1)
            )
            assert result.accepts(word) == expected


def test_distinguishable_pairs_and_classes(nfa_a):
    redundant = make_dfa(
        {"0": {"a": "1"}, "1": {"a": "2"}, "2": {"a": "1"}}, {"1", "2"}
    )
    assert redundant.distinguishable_pairs() == {
        frozenset({"0", "1"}),
        frozenset({"0", "2"}),
    }
    assert redundant.myhill_nerode_classes() == {
        frozenset({"0"}),
        frozenset({"1", "2"}),
    }
    assert make_dfa({"0": {}}, set()).myhill_nerode_classes() == {
        frozenset({"0"})
    }
    with pytest.raises(TypeError):
        nfa_a.distinguishable_pairs()
