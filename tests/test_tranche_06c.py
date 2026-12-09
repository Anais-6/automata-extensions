"""Tranche 6c : classes de Myhill-Nerode (n°59) et automates résiduels
(n°60).

Références indépendantes : équivalence de Nerode vérifiée mot à mot par
simulation de l'automate d'origine (``brute_equivalent``), quotients et
quotients premiers calculés sur des ensembles de mots courts.
"""

import itertools

import pytest

from automata_extensions.fa import ExtendedDFA, ExtendedNFA
from automata_extensions.regex import parse

from automata_samples import (
    all_words,
    dfa,
    even,
    gn,
    line,
    random_automata,
    ref_lang,
    reference_accepts,
    reference_isomorphic,
    single,
    single_final,
    twin,
)

PREFIXES = list(all_words(3))
SUFFIXES = list(all_words(6))
WORDS4 = list(all_words(4))
WORDS5 = list(all_words(5))


def brute_equivalent(automaton, u, v):
    """u⁻¹L = v⁻¹L sur les suffixes de longueur ≤ 6."""
    return all(
        reference_accepts(automaton, u + w) == reference_accepts(automaton, v + w)
        for w in SUFFIXES
    )


def residual(automaton, word, words=WORDS5):
    """Quotient word⁻¹L restreint aux mots courts."""
    return frozenset(w for w in words if reference_accepts(automaton, word + w))


def from_state(automaton, state):
    parameters = dict(automaton.input_parameters)
    parameters["initial_state"] = state
    return type(automaton)(**parameters)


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


# ----------------------------------------------------------------------
# n°59 — classes de Myhill-Nerode
# ----------------------------------------------------------------------


def test_59_classes_agree_with_the_definition():
    for automaton in random_automata(40, seed=59):
        representative = {w: automaton.nerode_class(w) for w in PREFIXES}
        for u, v in itertools.combinations(PREFIXES, 2):
            assert (representative[u] == representative[v]) == (
                brute_equivalent(automaton, u, v)
            ), (u, v)
            assert automaton.nerode_equivalent(u, v) == (
                representative[u] == representative[v]
            )


def test_59_representatives_are_the_shortest_words():
    for automaton in random_automata(80, seed=590):
        classes = automaton.nerode_classes()
        keys = list(classes)
        assert keys == sorted(keys, key=lambda w: (len(w), w))
        assert len(keys) == automaton.nerode_index()
        assert len(keys) == len(automaton.minimize().states)
        for key in keys:
            assert automaton.nerode_class(key) == key
        for word in PREFIXES:
            rep = automaton.nerode_class(word)
            assert (len(rep), rep) <= (len(word), word)


def test_59_quotients_are_the_left_quotients():
    for automaton in random_automata(60, seed=591):
        for rep, quotient in automaton.nerode_classes().items():
            assert isinstance(quotient, ExtendedDFA)
            assert quotient.input_symbols == automaton.input_symbols
            for word in WORDS4:
                assert quotient.accepts_input(word) == reference_accepts(
                    automaton, rep + word)


def test_59_index_matches_the_state_classes_of_the_determinized_dfa():
    """Autre voie : classes d'états (n°30) du DFA complet, accessibles."""
    for automaton in random_automata(80, seed=592):
        full = automaton.determinize().complete()
        reachable = full.accessible_states()
        count = sum(
            1 for block in full.myhill_nerode_classes() if block & reachable
        )
        assert automaton.nerode_index() == count


@pytest.mark.parametrize(
    "build, reps",
    [
        (line, ["", "a", "b", "ab"]),     # {ab} : ε, a, mort (b), ab
        (single, [""]),                   # ∅
        (single_final, ["", "a"]),        # {ε} : ε et mort
        (even, ["", "a", "b"]),           # nb pair de a, b mort
    ],
)
def test_59_known_classes(build, reps):
    assert list(build().nerode_classes()) == reps
    assert build().nerode_index() == len(reps)


def test_59_class_lookup_and_errors():
    machine = line()
    assert machine.nerode_class("") == ""
    assert machine.nerode_class("abb") == "b"
    assert machine.nerode_class("ba") == "b"
    assert machine.nerode_equivalent("b", "ba")
    assert not machine.nerode_equivalent("", "a")
    for call in (
        lambda: machine.nerode_class("ac"),
        lambda: machine.nerode_equivalent("c", "a"),
        lambda: machine.nerode_equivalent("a", "c"),
    ):
        with pytest.raises(ValueError):
            call()


def test_59_result_is_read_only_and_source_untouched():
    machine = twin()
    before = (set(machine.states), dict(machine.transitions))
    classes = machine.nerode_classes()
    with pytest.raises(TypeError):
        classes["x"] = None
    assert before == (set(machine.states), dict(machine.transitions))


def test_59_generalized_input():
    machine = gn()
    assert machine.nerode_index() == len(machine.minimize().states)
    assert machine.nerode_class("abbb") == machine.nerode_class("ab")


# ----------------------------------------------------------------------
# n°60 — automate résiduel
# ----------------------------------------------------------------------


def test_60_residual_automaton_is_the_minimal_dfa():
    for automaton in random_automata(150, seed=60):
        result = automaton.residual_automaton()
        assert reference_isomorphic(result, automaton.minimize())
        assert result.is_complete() and result.is_minimal()
        assert set(result.states) == {
            rep or "ε" for rep in automaton.nerode_classes()
        }


def test_60_exact_residual_automaton():
    result = line().residual_automaton()
    assert result.initial_state == "ε"
    assert result.final_states == {"ab"}
    assert {s: dict(row) for s, row in result.transitions.items()} == {
        "ε": {"a": "a", "b": "b"},
        "a": {"a": "b", "b": "ab"},
        "ab": {"a": "b", "b": "b"},
        "b": {"a": "b", "b": "b"},
    }
    assert result.language_equals(line())


def test_60_residual_automaton_reads_quotients():
    """Après lecture de u, l'état atteint est la classe de u, et il est
    final exactement quand u ∈ L."""
    for automaton in random_automata(60, seed=601):
        result = automaton.residual_automaton()
        for word in PREFIXES:
            state = result.initial_state
            for symbol in word:
                state = result.transitions[state][symbol]
            assert state == (automaton.nerode_class(word) or "ε")
            assert (state in result.final_states) == reference_accepts(
                automaton, word)


# ----------------------------------------------------------------------
# n°60 — automate résiduel canonique (RFSA)
# ----------------------------------------------------------------------


def brute_primes(automaton):
    """Représentants des quotients premiers, par ensembles de mots."""
    residuals = {rep: residual(automaton, rep)
                 for rep in automaton.nerode_classes()}
    primes = set()
    for rep, current in residuals.items():
        below = [r for r in residuals.values() if r < current]
        union = frozenset().union(*below) if below else frozenset()
        if union != current:
            primes.add(rep or "ε")
    return primes


def test_60_rfsa_recognizes_the_language():
    for automaton in random_automata(150, seed=602):
        rfsa = automaton.canonical_rfsa()
        accepted = {w for w in all_words(5) if rfsa.accepts_input(w)}
        assert accepted == ref_lang(automaton)


def test_60_rfsa_states_are_the_prime_residuals():
    for automaton in random_automata(100, seed=603):
        rfsa = automaton.canonical_rfsa()
        names = set(rfsa.states) - {"start"}
        expected = brute_primes(automaton)
        if ref_lang(automaton):
            assert names == expected
        else:  # langage vide : un état unique non final
            assert len(rfsa.states) == 1 and not rfsa.final_states


def test_60_each_state_recognizes_its_residual():
    for automaton in random_automata(60, seed=604):
        rfsa = automaton.canonical_rfsa()
        for state in set(rfsa.states) - {"start"}:
            word = "" if state == "ε" else state
            if not ref_lang(automaton):
                continue
            machine = from_state(rfsa, state)
            assert {w for w in WORDS4 if machine.accepts_input(w)} == {
                w for w in WORDS4 if reference_accepts(automaton, word + w)
            }


def test_60_rfsa_can_be_much_smaller_than_the_dfa():
    for n, size in [(2, 3), (3, 4), (4, 5)]:
        machine = nth_last_a(n)
        rfsa = machine.canonical_rfsa()
        assert len(rfsa.states) == size
        assert machine.nerode_index() == 2 ** n
        assert rfsa.language_equals(machine)


def test_60_rfsa_never_exceeds_the_dfa_plus_start():
    for automaton in random_automata(100, seed=605):
        assert len(automaton.canonical_rfsa().states) <= (
            automaton.nerode_index() + 1)


def test_60_several_initial_residuals_use_a_start_state():
    rfsa = parse("a*|b*").to_dfa().canonical_rfsa()
    assert rfsa.initial_state == "start"
    assert rfsa.transitions["start"] == {"": {"a", "b"}}
    assert {w for w in all_words(4) if rfsa.accepts_input(w)} == {
        "", "a", "aa", "aaa", "aaaa", "b", "bb", "bbb", "bbbb"}
    assert rfsa.states == {"start", "a", "b"}
    assert rfsa.final_states == {"a", "b"}


def test_60_trivial_languages():
    nothing = single().canonical_rfsa()
    assert len(nothing.states) == 1 and not nothing.final_states
    assert not nothing.accepts_input("")
    epsilon = single_final().canonical_rfsa()
    assert epsilon.accepts_input("") and not epsilon.accepts_input("a")
    everything = dfa({"0": {"a": "0", "b": "0"}}, {"0"}).canonical_rfsa()
    assert everything.states == {"ε"} and everything.final_states == {"ε"}
    assert {w for w in all_words(3) if everything.accepts_input(w)} == set(
        all_words(3))
