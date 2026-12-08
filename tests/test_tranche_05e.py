"""Tranche 5e : construction de Thompson (n°51) et NFA -> DFA (n°52).

Références indépendantes : appartenance par la définition du langage
(``regex_samples``) et construction des sous-ensembles écrite à part
(``reference_subsets``).
"""

import pytest

from automata_extensions.fa import ExtendedDFA, ExtendedNFA
from automata_extensions.regex import Regex, parse

from automata_samples import (
    all_words,
    eps,
    even,
    gn,
    line,
    messy,
    nondet,
    random_automata,
    ref_lang,
    reference_accepts,
    single,
    single_final,
)
from regex_samples import accepts_by_definition, trees

# ----------------------------------------------------------------------
# n°51 — Thompson
# ----------------------------------------------------------------------


def test_51_language_follows_the_definition():
    for tree in trees(count=200, seed=51):
        machine = ExtendedNFA.from_thompson(tree, "ab")
        for word in all_words(5):
            assert machine.accepts_input(word) == accepts_by_definition(
                tree, word
            ), (tree, word)


def test_51_structure_of_the_construction():
    """Deux états par nœud, un seul final, entrée sans arc entrant, sortie
    sans arc sortant."""
    for tree in trees(count=150, seed=52):
        machine = ExtendedNFA.from_thompson(tree)
        assert len(machine.states) == 2 * tree.size()
        assert len(machine.final_states) == 1
        (final,) = machine.final_states
        edges = machine._edges()
        assert all(t != machine.initial_state for _, _, t in edges)
        assert all(s != final for s, _, _ in edges)
        assert machine.initial_state == "q0"


def test_51_fragments_of_each_operator():
    leaf = ExtendedNFA.from_thompson("a")
    assert leaf.transitions["q0"] == {"a": {"q1"}}
    assert leaf.final_states == {"q1"}
    unit = ExtendedNFA.from_thompson("ε")
    assert unit.transitions["q0"] == {"": {"q1"}}
    void = ExtendedNFA.from_thompson("∅")
    assert void.states == {"q0", "q1"} and void._edges() == []
    union = ExtendedNFA.from_thompson("a|b")
    assert union.transitions["q0"][""] == {"q2", "q4"}
    star = ExtendedNFA.from_thompson("a*")
    assert star.transitions["q0"][""] == {"q2", "q1"}
    assert star.transitions["q3"][""] == {"q2", "q1"}
    assert star.transitions["q2"] == {"a": {"q3"}}


def test_51_concatenation_chains_the_factors():
    machine = ExtendedNFA.from_thompson("abc")
    assert machine.accepts_input("abc")
    for word in ["", "ab", "bc", "abcc", "cba"]:
        assert not machine.accepts_input(word)


def test_51_alphabet_and_input_forms():
    machine = ExtendedNFA.from_thompson("a", "bc")
    assert machine.input_symbols == {"a", "b", "c"}
    assert ExtendedNFA.from_thompson("ε").input_symbols == set()
    from_text = ExtendedNFA.from_thompson("a*b")
    from_tree = ExtendedNFA.from_thompson(parse("a*b"))
    assert from_text.language_equals(from_tree)
    assert parse("ab").to_nfa("c").input_symbols == {"a", "b", "c"}


def test_51_epsilon_and_empty_languages():
    assert ExtendedNFA.from_thompson("ε").accepts_input("")
    assert not ExtendedNFA.from_thompson("ε").accepts_input("a")
    assert not ExtendedNFA.from_thompson("∅", "a").accepts_input("")
    assert ExtendedNFA.from_thompson("a*").accepts_input("")
    assert not ExtendedNFA.from_thompson("a+").accepts_input("")
    assert ExtendedNFA.from_thompson("a+").accepts_input("aaa")


def test_51_agrees_with_the_derivative_automaton():
    for text in ["(a|b)*abb", "a*b|c", "(ab|ba)*", "a(b|c)*d?", "(a*b*)*"]:
        expr = parse(text)
        assert expr.to_nfa().language_equals(expr.to_dfa())


def test_51_escaped_symbols_are_letters():
    machine = ExtendedNFA.from_thompson(r"\*a")
    assert machine.accepts_input("*a")
    assert not machine.accepts_input("a")


def test_51_unknown_node_is_rejected():
    class Alien(Regex):
        def symbols(self):
            return frozenset()

    with pytest.raises(TypeError):
        ExtendedNFA.from_thompson(Alien())


# ----------------------------------------------------------------------
# n°52 — NFA -> DFA
# ----------------------------------------------------------------------


def reference_subsets(automaton):
    """Sous-ensembles accessibles, calculés à la main (ε-fermetures
    naïves), avec leurs transitions."""
    table = automaton.transitions

    def closed(states):
        seen, todo = set(states), list(states)
        while todo:
            q = todo.pop()
            for t in table.get(q, {}).get("", ()) \
                    if isinstance(automaton, ExtendedNFA) else ():
                if t not in seen:
                    seen.add(t)
                    todo.append(t)
        return frozenset(seen)

    def move(subset, a):
        out = set()
        for q in subset:
            target = table.get(q, {}).get(a)
            if target is None:
                continue
            out |= set(target) if isinstance(automaton, ExtendedNFA) \
                else {target}
        return closed(out)

    start = closed({automaton.initial_state})
    found, todo, delta = {start}, [start], {}
    while todo:
        current = todo.pop()
        for a in sorted(automaton.input_symbols):
            target = move(current, a)
            delta[(current, a)] = target
            if target not in found:
                found.add(target)
                todo.append(target)
    return start, found, delta


def nth_last_a(n):
    table = {"0": {"a": {"0", "1"}, "b": {"0"}}}
    for i in range(1, n):
        table[str(i)] = {"a": {str(i + 1)}, "b": {str(i + 1)}}
    return ExtendedNFA(
        states={str(i) for i in range(n + 1)},
        input_symbols={"a", "b"},
        transitions=table,
        initial_state="0",
        final_states={str(n)},
    )


def test_52_states_are_exactly_the_reachable_subsets():
    for automaton in random_automata(150, seed=52):
        if not isinstance(automaton, ExtendedNFA):
            continue
        start, found, delta = reference_subsets(automaton)
        result = automaton.nfa_to_dfa(rename=False)
        assert set(result.states) == found
        assert result.initial_state == start
        for (subset, a), target in delta.items():
            assert result.transitions[subset][a] == target
        assert result.final_states == {
            s for s in found if s & set(automaton.final_states)
        }


def test_52_language_is_preserved():
    for automaton in random_automata(120, seed=53):
        result = automaton.nfa_to_dfa()
        assert result.is_complete()
        assert frozenset(
            w for w in all_words(5) if reference_accepts(result, w)
        ) == ref_lang(automaton)


def test_52_renamed_states_are_breadth_first_integers():
    result = nondet().nfa_to_dfa()
    assert result.states == {0, 1, 2}
    assert result.initial_state == 0
    assert result.transitions[0] == {"a": 1, "b": 2}
    assert result.final_states == {1}
    named = nondet().nfa_to_dfa(rename=False)
    assert frozenset({"0"}) in named.states
    assert frozenset({"0", "1"}) in named.states
    assert frozenset() in named.states


def test_52_partial_version_drops_the_sink():
    partial = nondet().nfa_to_dfa(complete=False)
    assert partial.states == {0, 1}
    assert not partial.is_complete()
    assert partial.transitions[0] == {"a": 1}
    assert partial.language_equals(nondet())
    assert partial.allow_partial and not nondet().nfa_to_dfa().allow_partial
    named = nondet().nfa_to_dfa(complete=False, rename=False)
    assert frozenset() not in named.states
    # le puits n'est retiré que s'il était atteint
    for automaton in random_automata(60, seed=54):
        _, found, _ = reference_subsets(automaton)
        full = automaton.nfa_to_dfa()
        cut = automaton.nfa_to_dfa(complete=False)
        removed = 1 if frozenset() in found else 0
        assert len(cut.states) == len(full.states) - removed
        assert cut.language_equals(automaton)


def test_52_exponential_blowup():
    assert len(nth_last_a(3).nfa_to_dfa().states) == 8
    assert len(nth_last_a(4).nfa_to_dfa().states) == 16


def test_52_epsilon_closures_are_followed():
    result = eps().nfa_to_dfa(rename=False)
    assert result.initial_state == frozenset({"0", "1"})
    assert result.accepts_input("a")
    assert not result.accepts_input("")
    assert "3" not in set().union(*result.states)  # état inaccessible


def test_52_deterministic_and_generalized_inputs():
    machine = messy()
    result = machine.nfa_to_dfa()
    assert result.language_equals(machine)
    assert len(result.states) == 4  # {0}, {1}, {p} et l'ensemble vide
    generalized = gn().nfa_to_dfa()
    assert generalized.language_equals(gn())
    assert generalized.states == set(range(len(generalized.states)))


def test_52_trivial_automata():
    assert single().nfa_to_dfa().final_states == set()
    assert single_final().nfa_to_dfa().accepts_input("")
    assert len(even().nfa_to_dfa().states) == 3  # 2 états + puits (lettre b)
    assert len(line().nfa_to_dfa().states) == 4  # 3 états + puits


def test_52_does_not_modify_the_source():
    source = nth_last_a(2)
    before = {q: {a: set(t) for a, t in r.items()}
              for q, r in source.transitions.items()}
    source.nfa_to_dfa()
    assert before == {q: {a: set(t) for a, t in r.items()}
                      for q, r in source.transitions.items()}
    assert isinstance(nondet().nfa_to_dfa(), ExtendedDFA)


def test_52_matches_determinize_and_minimize():
    for automaton in random_automata(60, seed=55):
        assert automaton.nfa_to_dfa().language_equals(automaton.determinize())
