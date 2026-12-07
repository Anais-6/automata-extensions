"""Tranche 5c : algorithmes n°47 et 48 (quotients à gauche et à droite)."""

import itertools

import pytest

from automata_samples import (
    dfa, diamond, eps, even, gn, gnfa, line, loop, messy, nfa, nondet,
    random_automata, ref_lang, reference_accepts, single, single_final,
    twin,
)
from automata_extensions.fa import ExtendedDFA, ExtendedNFA

SAMPLES = [line, loop, single, single_final, messy, even, twin, diamond,
           eps, nondet, gn]
NAMES = [make.__name__ for make in SAMPLES]
WORDS = ["", "a", "b", "ab", "aa", "ba", "aab", "bb"]
BOUND = 8
LANG = {make.__name__: ref_lang(make(), BOUND) for make in SAMPLES}


def snapshot(machine):
    return (
        set(machine.states),
        repr(sorted(machine._edges(), key=repr)),
        machine.initial_state,
        set(machine._finals()),
    )


def words(length):
    for size in range(length + 1):
        for letters in itertools.product("ab", repeat=size):
            yield "".join(letters)


def lang(machine, length):
    """Langage borné d'un DFA/NFA par simulation indépendante."""
    return frozenset(w for w in words(length)
                     if reference_accepts(machine, w))


def left_def(language, u, length):
    """{v : uv ∈ L} d'après la définition, mots de longueur ≤ length."""
    return frozenset(w[len(u):] for w in language
                     if w.startswith(u) and len(w) - len(u) <= length)


def right_def(language, u, length):
    """{v : vu ∈ L} d'après la définition, mots de longueur ≤ length."""
    return frozenset(w[:len(w) - len(u)] for w in language
                     if w.endswith(u) and len(w) - len(u) <= length)


def mirror(language):
    return frozenset(w[::-1] for w in language)


# ---------------------------------------------------------------------------
# 47. left_quotient
# ---------------------------------------------------------------------------

def test_47_examples_on_a_small_language():
    # line reconnaît exactement {ab}.
    assert lang(line().left_quotient(""), 3) == {"ab"}
    assert lang(line().left_quotient("a"), 3) == {"b"}
    assert lang(line().left_quotient("ab"), 3) == {""}
    assert lang(line().left_quotient("b"), 3) == frozenset()
    assert lang(line().left_quotient("abb"), 3) == frozenset()


@pytest.mark.parametrize("make", SAMPLES, ids=NAMES)
def test_47_matches_the_definition(make):
    machine = make()
    for u in WORDS:
        result = machine.left_quotient(u)
        assert lang(result, 5) == left_def(LANG[make.__name__], u, 5), u


def test_47_dfa_gives_a_partial_dfa_on_accessible_states():
    machine = twin()
    result = machine.left_quotient("a")
    assert isinstance(result, ExtendedDFA)
    assert result.initial_state == machine.transitions["0"]["a"]
    assert result.states <= machine.states
    assert result.accessible_states() == result.states
    assert result.input_symbols == machine.input_symbols


def test_47_only_states_accessible_from_the_new_start_are_kept():
    # messy : 0 -a-> 1 (final), 0 -b-> p ; p et x ne sont pas atteints.
    result = messy().left_quotient("a")
    assert result.initial_state == "1"
    assert result.states == {"1"}


def test_47_dfa_keeps_original_state_names_and_transitions():
    machine = even()
    result = machine.left_quotient("a")
    assert result.initial_state == "1"
    assert result.transitions["1"] == machine.transitions["1"]


def test_47_nfa_gives_an_nfa():
    assert isinstance(nondet().left_quotient("a"), ExtendedNFA)
    assert isinstance(eps().left_quotient("a"), ExtendedNFA)


def test_47_several_reached_states_get_a_fresh_initial_state():
    # nondet lit « a » et atteint {0, 1}.
    result = nondet().left_quotient("a")
    assert result.initial_state == "start"
    assert result.transitions["start"][""] == {"0", "1"}


def test_47_single_reached_state_keeps_the_original_graph():
    result = nondet().left_quotient("")
    assert result.initial_state == "0"
    assert result.states == nondet().states


def test_47_fresh_name_avoids_collision():
    machine = nfa({"start": {"a": {"start", "x"}}, "x": {}},
                  {"start", "x"}, {"x"}, initial="start")
    result = machine.left_quotient("a")
    assert result.initial_state == "start'"
    assert result.transitions["start'"][""] == {"start", "x"}


def test_47_epsilon_closure_is_taken_into_account():
    # eps : 0 -ε-> 1, 1 -a-> 2 ; après « a » on est en 2.
    result = eps().left_quotient("a")
    assert lang(result, 3) == left_def(LANG["eps"], "a", 3)
    assert result.initial_state == "2"


@pytest.mark.parametrize("make", [line, even, nondet, eps])
def test_47_unreadable_word_gives_the_empty_language(make):
    machine = make()
    for u in ("bbbbbb", "c", "ac"):
        result = machine.left_quotient(u)
        assert result.is_empty()
        assert len(result.states) == 1 and not result.final_states
        assert result.input_symbols == machine.input_symbols


def test_47_gnfa_operand():
    machine = gnfa({("i", "f"): "ab*"})
    result = machine.left_quotient("ab")
    assert lang(result, 4) == {"", "b", "bb", "bbb", "bbbb"}
    assert isinstance(result, ExtendedNFA)


def test_47_membership_relation():
    machine = twin()
    for u in ("a", "ab", "aab"):
        result = machine.left_quotient(u)
        for v in words(6):
            assert result.accepts(v) == machine.accepts(u + v)


def test_47_composition():
    for machine in random_automata(40):
        one = machine.left_quotient("a").left_quotient("b")
        assert lang(one, 5) == lang(machine.left_quotient("ab"), 5)


def test_47_does_not_modify():
    for make in SAMPLES:
        machine = make()
        before = snapshot(machine)
        machine.left_quotient("a")
        assert snapshot(machine) == before


def test_47_minify():
    result = twin().left_quotient("a", minify=True)
    assert isinstance(result, ExtendedDFA) and result.is_minimal()
    assert result.states == set(range(len(result.states)))
    assert lang(result, 5) == left_def(LANG["twin"], "a", 5)


def test_47_random_automata_match_the_definition():
    for machine in random_automata(80):
        language = lang(machine, BOUND)
        for u in ("", "a", "ab", "bba"):
            assert lang(machine.left_quotient(u), 4) == \
                left_def(language, u, 4)


# ---------------------------------------------------------------------------
# 48. right_quotient
# ---------------------------------------------------------------------------

def test_48_examples_on_a_small_language():
    assert lang(line().right_quotient(""), 3) == {"ab"}
    assert lang(line().right_quotient("b"), 3) == {"a"}
    assert lang(line().right_quotient("ab"), 3) == {""}
    assert lang(line().right_quotient("a"), 3) == frozenset()
    assert lang(line().right_quotient("aab"), 3) == frozenset()


@pytest.mark.parametrize("make", SAMPLES, ids=NAMES)
def test_48_matches_the_definition(make):
    machine = make()
    for u in WORDS:
        result = machine.right_quotient(u)
        assert lang(result, 5) == right_def(LANG[make.__name__], u, 5), u


def test_48_returns_an_nfa_with_the_same_alphabet():
    for make in (line, even, nondet, eps, gn):
        machine = make()
        result = machine.right_quotient("a")
        assert isinstance(result, ExtendedNFA)
        assert result.input_symbols == machine.input_symbols


def test_48_empty_word_keeps_the_language():
    for make in SAMPLES:
        assert lang(make().right_quotient(""), 5) == \
            right_def(LANG[make.__name__], "", 5)


def test_48_empty_word_belongs_to_the_quotient_iff_u_is_in_the_language():
    machine = twin()
    for u in WORDS:
        assert machine.right_quotient(u).accepts("") == machine.accepts(u)


def test_48_word_that_ends_no_word_gives_the_empty_language():
    for u in ("bbb", "c", "ca"):
        assert even().right_quotient(u).is_empty()


def test_48_gnfa_operand():
    machine = gnfa({("i", "f"): "ab*"})
    result = machine.right_quotient("bb")
    assert lang(result, 4) == {"a", "ab", "abb", "abbb"}


def test_48_is_dual_to_the_left_quotient():
    for machine in random_automata(60):
        for u in ("a", "ab", "ba"):
            right = lang(machine.right_quotient(u), 4)
            dual = lang(machine.reverse().left_quotient(u[::-1]), 4)
            assert right == mirror(dual)


def test_48_composition():
    for machine in random_automata(40):
        one = machine.right_quotient("b").right_quotient("a")
        assert lang(one, 5) == lang(machine.right_quotient("ab"), 5)


def test_48_left_and_right_quotients_commute():
    for machine in random_automata(40):
        first = machine.left_quotient("a").right_quotient("b")
        second = machine.right_quotient("b").left_quotient("a")
        assert lang(first, 4) == lang(second, 4)


def test_48_does_not_modify():
    for make in SAMPLES:
        machine = make()
        before = snapshot(machine)
        machine.right_quotient("a")
        assert snapshot(machine) == before


def test_48_minify():
    result = twin().right_quotient("a", minify=True)
    assert isinstance(result, ExtendedDFA) and result.is_minimal()
    assert result.states == set(range(len(result.states)))
    assert lang(result, 5) == right_def(LANG["twin"], "a", 5)


def test_48_random_automata_match_the_definition():
    for machine in random_automata(80):
        language = lang(machine, BOUND)
        for u in ("", "a", "ab", "bba"):
            assert lang(machine.right_quotient(u), 4) == \
                right_def(language, u, 4)
