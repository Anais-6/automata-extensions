"""Tranche 4a : algorithmes n°31 à 35, au moins 15 tests chacun."""

import random

import pytest

from automata_samples import (
    all_words, chain, diamond, dfa, eps, even, gn, gnfa, line, loop, messy,
    nfa, nondet, random_automata, ref_lang, reference_accepts,
    reference_isomorphic, run_from, shuffled_names, single, single_final,
    twin,
)
from automata_extensions.fa import ExtendedDFA, ExtendedGNFA, ExtendedNFA


def snapshot(machine):
    """Copie comparable de l'automate pour vérifier l'immuabilité."""
    return (
        set(machine.states),
        repr(sorted(machine._edges(), key=repr)),
        machine.initial_state,
        set(machine._finals()),
    )


def nth_from_last(n):
    """NFA du langage « la n-ième lettre avant la fin est a »."""
    states = [str(i) for i in range(n + 1)]
    table = {"0": {"a": {"0", "1"}, "b": {"0"}}}
    for i in range(1, n):
        table[str(i)] = {"a": {str(i + 1)}, "b": {str(i + 1)}}
    table[str(n)] = {}
    return nfa(table, states, {str(n)})


def ref_dfa_lang(machine, length=6):
    """Langage borné d'un DFA, par simulation indépendante."""
    return frozenset(
        w for w in all_words(length)
        if run_from(machine, machine.initial_state, w)
    )


def ref_min_size(machine):
    """Taille du DFA minimal complet par comparaison de comportements.

    Les états accessibles de la complétion sont distingués par la liste de
    leurs réponses sur tous les mots courts (référence sans Hopcroft).
    """
    sink = "#sink"
    delta = {
        q: {a: machine.transitions.get(q, {}).get(a, sink) for a in "ab"}
        for q in machine.states
    }
    delta[sink] = {"a": sink, "b": sink}
    seen, todo = {machine.initial_state}, [machine.initial_state]
    while todo:
        q = todo.pop()
        for a in "ab":
            if delta[q][a] not in seen:
                seen.add(delta[q][a])
                todo.append(delta[q][a])
    words = list(all_words(9))

    def behaviour(state):
        result = []
        for w in words:
            cur = state
            for a in w:
                cur = delta[cur][a]
            result.append(cur in machine.final_states)
        return tuple(result)

    return len({behaviour(q) for q in seen})


def dfas_only():
    return [m for m in random_automata() if isinstance(m, ExtendedDFA)]


def nfas_only():
    return [m for m in random_automata() if isinstance(m, ExtendedNFA)]


# ---------------------------------------------------------------------------
# 31. is_minimal
# ---------------------------------------------------------------------------

def test_31_partial_line_is_minimal():
    # La complétion a 4 états (0, 1, 2, puits) deux à deux distincts.
    assert line().is_minimal()


def test_31_loop_is_minimal():
    assert loop().is_minimal()


def test_31_single_partial_is_not_minimal():
    # État mort sans transitions : équivalent au puits de la complétion.
    assert not single().is_minimal()


def test_31_single_complete_dead_state_is_minimal():
    machine = dfa({"0": {"a": "0", "b": "0"}}, set())
    assert machine.is_minimal()


def test_31_single_final_is_minimal():
    assert single_final().is_minimal()


def test_31_even_is_minimal():
    assert even().is_minimal()


def test_31_twin_is_minimal():
    # Quatre états distincts ; la complétion ajoute seulement le puits.
    assert twin().is_minimal()


def test_31_diamond_is_not_minimal():
    assert not diamond().is_minimal()


def test_31_messy_is_not_minimal():
    assert not messy().is_minimal()


def test_31_unreachable_state_is_not_minimal():
    machine = dfa({"0": {"a": "0", "b": "0"}, "1": {"a": "0"}}, {"0"})
    assert not machine.is_minimal()


def test_31_equivalent_finals_not_minimal():
    machine = dfa({"0": {"a": "1"}, "1": {"a": "2"}, "2": {"a": "1"}},
                  {"1", "2"})
    assert not machine.is_minimal()


def test_31_explicit_sink_with_missing_transition_not_minimal():
    # "p" est un puits explicite et "0" n'a pas de b : p ≡ état implicite.
    machine = dfa({"0": {"a": "1"}, "1": {}, "p": {"a": "p", "b": "p"}},
                  {"1"})
    assert not machine.is_minimal()


def test_31_complete_minimal_with_sink():
    machine = dfa({"0": {"a": "1", "b": "p"}, "1": {"a": "p", "b": "p"},
                   "p": {"a": "p", "b": "p"}}, {"1"})
    assert machine.is_minimal()


def test_31_minimal_result_is_minimal():
    for make in (line, loop, single, single_final, messy, even, twin,
                 diamond):
        assert make().minimize().is_minimal()


def test_31_rejects_nfa():
    with pytest.raises(TypeError):
        nondet().is_minimal()


def test_31_rejects_gnfa():
    with pytest.raises(TypeError):
        gn().is_minimal()


def test_31_does_not_modify():
    for make in (line, twin, messy):
        machine = make()
        before = snapshot(machine)
        machine.is_minimal()
        assert snapshot(machine) == before


def test_31_matches_reference_on_random_dfas():
    for machine in dfas_only():
        expected = _all_accessible(machine) and ref_min_size(machine) == (
            len(machine.states) + (0 if machine.is_complete() else 1)
        )
        assert machine.is_minimal() == expected


def _all_accessible(machine):
    seen, todo = {machine.initial_state}, [machine.initial_state]
    while todo:
        for t in machine.transitions.get(todo.pop(), {}).values():
            if t not in seen:
                seen.add(t)
                todo.append(t)
    return seen == set(machine.states)


def test_31_renaming_does_not_change_answer():
    rng = random.Random(5)
    for machine in dfas_only()[:40]:
        assert shuffled_names(machine, rng).is_minimal() == \
            machine.is_minimal()


# ---------------------------------------------------------------------------
# 32. minimize
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "make, size",
    [(loop, 2), (line, 4), (single, 1), (single_final, 2), (even, 3),
     (messy, 3), (diamond, 4), (twin, 5)],
)
def test_32_expected_sizes(make, size):
    assert len(make().minimize().states) == size


def test_32_result_is_complete_dfa():
    for make in (line, loop, single, messy, even, twin, diamond, eps,
                 nondet, gn):
        result = make().minimize()
        assert isinstance(result, ExtendedDFA)
        assert result.is_complete()


def test_32_states_are_integers_and_initial_is_zero():
    result = twin().minimize()
    assert result.states == set(range(len(result.states)))
    assert result.initial_state == 0


def test_32_preserves_language_on_samples():
    for make in (line, loop, single, single_final, messy, even, twin,
                 diamond, eps, nondet, gn):
        machine = make()
        assert ref_lang(machine.minimize(), 6) == ref_lang(machine, 6)


def test_32_accepts_agree_word_by_word():
    machine = twin()
    result = machine.minimize()
    for word in all_words(7):
        assert result.accepts(word) == reference_accepts(machine, word)


def test_32_is_idempotent_up_to_isomorphism():
    for make in (line, loop, messy, even, twin, diamond, eps, nondet, gn):
        once = make().minimize()
        twice = once.minimize()
        assert reference_isomorphic(once, twice)


def test_32_idempotent_on_state_count():
    for machine in random_automata(60):
        assert len(machine.minimize().minimize().states) == \
            len(machine.minimize().states)


def test_32_equivalent_automata_have_isomorphic_minima():
    first = even()
    second = dfa({"0": {"a": "1"}, "1": {"a": "2"}, "2": {"a": "3"},
                  "3": {"a": "0"}}, {"0", "2"})
    assert reference_isomorphic(first.minimize(), second.minimize())


def test_32_nfa_and_dfa_for_same_language_agree():
    # a+ : NFA nondet et DFA à deux états.
    other = dfa({"0": {"a": "1"}, "1": {"a": "1"}}, {"1"})
    assert reference_isomorphic(nondet().minimize(), other.minimize())


def test_32_empty_language_gives_single_state():
    result = single().minimize()
    assert len(result.states) == 1 and not result.final_states


def test_32_sigma_star_gives_single_state():
    machine = dfa({"0": {"a": "0", "b": "0"}}, {"0"})
    result = machine.minimize()
    assert len(result.states) == 1 and result.final_states == {0}


def test_32_removes_unreachable_states():
    machine = dfa({"0": {"a": "0", "b": "0"}, "1": {"a": "0"}}, {"0"})
    assert len(machine.minimize().states) == 1


def test_32_merges_equivalent_states():
    machine = dfa({"0": {"a": "1"}, "1": {"a": "2"}, "2": {"a": "1"}},
                  {"1", "2"})
    assert len(machine.minimize().states) == 3  # 0, {1,2}, puits


def test_32_does_not_modify_original():
    for make in (line, twin, messy, eps, nondet, gn):
        machine = make()
        before = snapshot(machine)
        machine.minimize()
        assert snapshot(machine) == before


def test_32_keeps_alphabet():
    assert twin().minimize().input_symbols == {"a", "b"}


def test_32_size_matches_independent_reference_on_random_dfas():
    for machine in dfas_only():
        assert len(machine.minimize().states) == ref_min_size(machine)


def test_32_large_random_dfas_match_reference():
    """DFA complets de 8 à 14 états : exerce les découpages en cascade."""
    rng = random.Random(77)
    for _ in range(150):
        size = rng.randint(8, 14)
        table = {
            str(i): {a: str(rng.randrange(size)) for a in "ab"}
            for i in range(size)
        }
        finals = {str(i) for i in range(size) if rng.random() < 0.3}
        machine = dfa(table, finals)
        result = machine.minimize()
        assert len(result.states) == ref_min_size(machine)
        assert result.is_minimal()
        for word in list(all_words(7))[::5]:
            assert result.accepts(word) == run_from(machine, "0", word)


def test_32_language_preserved_on_random_automata():
    for machine in random_automata():
        assert ref_lang(machine.minimize(), 6) == ref_lang(machine, 6)


def test_32_minimal_is_not_larger_than_determinized():
    for machine in random_automata(60):
        assert len(machine.minimize().states) <= \
            len(machine.determinize().states)


def test_32_unique_up_to_renaming():
    rng = random.Random(8)
    for machine in dfas_only()[:40]:
        assert reference_isomorphic(
            machine.minimize(), shuffled_names(machine, rng).minimize()
        )


def test_32_long_chain():
    machine = chain(30)
    assert len(machine.minimize().states) == 31


def test_32_counting_modulo_blocks_merge():
    # Compte des a modulo 5 : 5 états tous distincts (final = 0).
    table = {str(i): {"a": str((i + 1) % 5), "b": str(i)}
             for i in range(5)}
    machine = dfa(table, {"0"})
    assert len(machine.minimize().states) == 5
    assert machine.is_minimal()


def test_32_redundant_modulo_collapses():
    # Modulo 6 en ne regardant que la parité : 2 états suffisent.
    table = {str(i): {"a": str((i + 1) % 6), "b": str(i)}
             for i in range(6)}
    machine = dfa(table, {"0", "2", "4"})
    assert len(machine.minimize().states) == 2


def test_32_nth_from_last_minimum_is_two_pow_n():
    assert len(nth_from_last(3).minimize().states) == 8


# ---------------------------------------------------------------------------
# 33. is_deterministic
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("make", [line, loop, single, single_final, messy,
                                  even, twin, diamond])
def test_33_every_dfa_is_deterministic(make):
    assert make().is_deterministic()


def test_33_nfa_with_two_targets_is_not():
    assert not nondet().is_deterministic()


def test_33_nfa_with_epsilon_is_not():
    assert not eps().is_deterministic()


def test_33_nfa_with_single_targets_is_deterministic():
    machine = nfa({"0": {"a": {"1"}, "b": {"0"}}, "1": {"a": {"1"}}},
                  {"0", "1"}, {"1"})
    assert machine.is_deterministic()


def test_33_nfa_with_empty_epsilon_set_is_deterministic():
    machine = nfa({"0": {"a": {"1"}, "": set()}, "1": {}}, {"0", "1"},
                  {"1"})
    assert machine.is_deterministic()


def test_33_nfa_with_empty_transitions_is_deterministic():
    assert nfa({"0": {}}, {"0"}, {"0"}).is_deterministic()


def test_33_nfa_with_epsilon_to_self_is_not():
    machine = nfa({"0": {"": {"0"}}}, {"0"}, {"0"})
    assert not machine.is_deterministic()


def test_33_nfa_non_determinism_in_second_state():
    machine = nfa(
        {"0": {"a": {"1"}}, "1": {"b": {"0", "1"}}}, {"0", "1"}, {"1"}
    )
    assert not machine.is_deterministic()


def test_33_gnfa_sample_is_not():
    # Étiquette ε et arête vers puits : pas de lettres isolées partout.
    assert not gn().is_deterministic()


def test_33_gnfa_single_symbols_distinct_is_deterministic():
    machine = gnfa({("i", "m"): "a", ("m", "f"): "b", ("i", "f"): "b"},
                   inner=("m",))
    assert machine.is_deterministic()


def test_33_gnfa_same_symbol_twice_from_same_source_is_not():
    machine = gnfa({("i", "m"): "a", ("i", "f"): "a"}, inner=("m",))
    assert not machine.is_deterministic()


def test_33_gnfa_union_label_is_not():
    machine = gnfa({("i", "f"): "a|b"})
    assert not machine.is_deterministic()


def test_33_gnfa_star_label_is_not():
    machine = gnfa({("i", "f"): "a*"})
    assert not machine.is_deterministic()


def test_33_gnfa_without_edges_is_deterministic():
    assert gnfa({}).is_deterministic()


def test_33_returns_bool():
    for make in (line, nondet, gn):
        assert isinstance(make().is_deterministic(), bool)


def test_33_does_not_modify():
    for make in (eps, nondet, gn):
        machine = make()
        before = snapshot(machine)
        machine.is_deterministic()
        assert snapshot(machine) == before


def test_33_determinized_nfa_is_deterministic():
    for machine in nfas_only():
        assert machine.determinize().is_deterministic()


def test_33_random_nfas_match_reference():
    for machine in nfas_only():
        expected = all(
            len(targets) <= 1 and (label != "" or not targets)
            for row in machine.transitions.values()
            for label, targets in row.items()
        )
        assert machine.is_deterministic() == expected


def test_33_renaming_invariant():
    rng = random.Random(1)
    for machine in nfas_only()[:40]:
        assert shuffled_names(machine, rng).is_deterministic() == \
            machine.is_deterministic()


# ---------------------------------------------------------------------------
# 34. epsilon_closure
# ---------------------------------------------------------------------------

def chain_eps():
    """0 -ε-> 1 -ε-> 2, 2 -a-> 3, 4 -ε-> 4 ; état isolé 5."""
    return nfa(
        {"0": {"": {"1"}}, "1": {"": {"2"}}, "2": {"a": {"3"}},
         "3": {}, "4": {"": {"4"}}, "5": {}},
        {"0", "1", "2", "3", "4", "5"}, {"3"},
    )


def test_34_single_state_chain():
    assert chain_eps().epsilon_closure("0") == {"0", "1", "2"}


def test_34_middle_of_chain():
    assert chain_eps().epsilon_closure("1") == {"1", "2"}


def test_34_end_of_chain():
    assert chain_eps().epsilon_closure("2") == {"2"}


def test_34_self_loop():
    assert chain_eps().epsilon_closure("4") == {"4"}


def test_34_isolated_state():
    assert chain_eps().epsilon_closure("5") == {"5"}


def test_34_set_of_states():
    assert chain_eps().epsilon_closure({"1", "4"}) == {"1", "2", "4"}


def test_34_empty_set():
    assert chain_eps().epsilon_closure(set()) == frozenset()


def test_34_accepts_list_and_tuple_of_states():
    machine = chain_eps()
    assert machine.epsilon_closure(["0", "5"]) == {"0", "1", "2", "5"}
    assert machine.epsilon_closure(("2", "3")) == {"2", "3"}


def test_34_accepts_frozenset():
    assert chain_eps().epsilon_closure(frozenset({"0"})) == {"0", "1", "2"}


def test_34_returns_frozenset():
    assert isinstance(chain_eps().epsilon_closure("0"), frozenset)


def test_34_ignores_letter_transitions():
    assert chain_eps().epsilon_closure("2") == {"2"}


def test_34_cycle_sample():
    assert eps().epsilon_closure("0") == {"0", "1"}
    assert eps().epsilon_closure("1") == {"0", "1"}
    assert eps().epsilon_closure("2") == {"2"}


def test_34_unknown_state_raises():
    with pytest.raises(ValueError):
        chain_eps().epsilon_closure("zzz")


def test_34_unknown_state_in_set_raises():
    with pytest.raises(ValueError):
        chain_eps().epsilon_closure({"0", "zzz"})


def test_34_dfa_closure_is_identity():
    machine = even()
    assert machine.epsilon_closure("0") == {"0"}
    assert machine.epsilon_closure({"0", "1"}) == {"0", "1"}


def test_34_gnfa_follows_epsilon_labels():
    assert "f" in gn().epsilon_closure("m")
    assert gn().epsilon_closure("i") == {"i"}


def test_34_does_not_modify():
    machine = chain_eps()
    before = snapshot(machine)
    machine.epsilon_closure({"0", "4"})
    assert snapshot(machine) == before


def test_34_contains_the_argument():
    for machine in nfas_only():
        for q in machine.states:
            assert q in machine.epsilon_closure(q)


def test_34_idempotent_and_transitive():
    for machine in nfas_only():
        for q in machine.states:
            closed = machine.epsilon_closure(q)
            assert machine.epsilon_closure(closed) == closed


def test_34_union_property():
    for machine in nfas_only()[:40]:
        states = sorted(machine.states)
        union = frozenset().union(
            *(machine.epsilon_closure(q) for q in states)
        )
        assert machine.epsilon_closure(states) == union


def test_34_matches_naive_reference():
    for machine in nfas_only():
        for q in machine.states:
            expected, changed = {q}, True
            while changed:
                changed = False
                for p in list(expected):
                    for t in machine.transitions.get(p, {}).get("", ()):
                        if t not in expected:
                            expected.add(t)
                            changed = True
            assert machine.epsilon_closure(q) == expected


# ---------------------------------------------------------------------------
# 35. determinize
# ---------------------------------------------------------------------------

def test_35_returns_complete_dfa():
    for make in (line, loop, eps, nondet, gn, messy):
        result = make().determinize()
        assert isinstance(result, ExtendedDFA)
        assert result.is_complete()


def test_35_default_states_are_frozensets_for_nfa():
    result = nondet().determinize()
    assert all(isinstance(q, frozenset) for q in result.states)


def test_35_nondet_structure():
    result = nondet().determinize()
    assert result.initial_state == frozenset({"0"})
    assert frozenset({"0", "1"}) in result.states
    assert frozenset() in result.states
    assert len(result.states) == 3


def test_35_initial_state_is_epsilon_closure():
    result = eps().determinize()
    assert result.initial_state == frozenset({"0", "1"})


def test_35_only_reachable_subsets():
    result = nondet().determinize()
    assert frozenset({"1"}) not in result.states


def test_35_rename_gives_integers():
    result = nondet().determinize(rename=True)
    assert result.states == set(range(len(result.states)))
    assert result.initial_state == 0


def test_35_rename_preserves_language():
    for make in (eps, nondet, gn):
        machine = make()
        assert ref_lang(machine.determinize(rename=True), 6) == \
            ref_lang(machine, 6)


def test_35_gnfa_states_are_integers():
    result = gn().determinize()
    assert result.states == set(range(len(result.states)))


def test_35_dfa_input_is_completed_not_changed_in_language():
    machine = line()
    result = machine.determinize()
    assert ref_lang(result, 6) == ref_lang(machine, 6)
    assert result.is_complete()


def test_35_preserves_alphabet():
    assert eps().determinize().input_symbols == {"a", "b"}


@pytest.mark.parametrize("make", [line, loop, single, single_final, messy,
                                  even, twin, diamond, eps, nondet, gn])
def test_35_language_equal_on_samples(make):
    machine = make()
    assert ref_lang(machine.determinize(), 6) == ref_lang(machine, 6)


def test_35_result_is_deterministic():
    for make in (eps, nondet, gn):
        assert make().determinize().is_deterministic()


def test_35_accepts_matches_word_by_word():
    machine = nondet()
    result = machine.determinize()
    for word in all_words(6):
        assert result.accepts(word) == reference_accepts(machine, word)


def test_35_empty_language_nfa():
    machine = nfa({"0": {"a": {"0"}}}, {"0"}, set())
    result = machine.determinize()
    assert not result.final_states
    assert not result.accepts("aaa")


def test_35_epsilon_language_nfa():
    machine = nfa({"0": {}}, {"0"}, {"0"})
    result = machine.determinize()
    assert result.accepts("") and not result.accepts("a")


def test_35_nth_from_last_blowup():
    assert len(nth_from_last(4).determinize().states) == 16


def test_35_nth_from_last_language():
    machine = nth_from_last(3)
    result = machine.determinize()
    for word in all_words(7):
        expected = len(word) >= 3 and word[-3] == "a"
        assert result.accepts(word) == expected


def test_35_does_not_modify():
    for make in (eps, nondet, gn):
        machine = make()
        before = snapshot(machine)
        machine.determinize()
        assert snapshot(machine) == before


def test_35_deterministic_and_idempotent_language():
    machine = nondet()
    once = machine.determinize()
    twice = once.determinize()
    assert ref_lang(once, 6) == ref_lang(twice, 6)
    assert len(twice.states) == len(once.states)


def test_35_random_nfas_language_preserved():
    for machine in random_automata():
        assert ref_lang(machine.determinize(), 6) == ref_lang(machine, 6)


def test_35_random_results_complete_and_deterministic():
    for machine in random_automata(80):
        result = machine.determinize()
        assert result.is_complete() and result.is_deterministic()


def test_35_state_count_bounded_by_power_set():
    for machine in nfas_only():
        assert len(machine.determinize().states) <= 2 ** len(machine.states)


def test_35_final_states_contain_a_final():
    for machine in nfas_only():
        result = machine.determinize()
        for subset in result.final_states:
            assert subset & set(machine.final_states)
        for subset in result.states - result.final_states:
            assert not subset & set(machine.final_states)


def test_35_renaming_keeps_isomorphic_result():
    rng = random.Random(2)
    for machine in nfas_only()[:30]:
        first = machine.determinize(rename=True)
        second = shuffled_names(machine, rng).determinize(rename=True)
        assert reference_isomorphic(first, second)
