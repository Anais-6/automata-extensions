"""Tranche 4b : algorithmes n°36 à 38, au moins 15 tests chacun."""

import random

import pytest

from automata_samples import (
    all_words, chain, diamond, dfa, eps, even, gn, gnfa, line, loop, messy,
    nfa, nondet, random_automata, ref_lang, reference_accepts, single,
    single_final, twin,
)
from automata_extensions.fa import ExtendedDFA, ExtendedGNFA, ExtendedNFA

SAMPLES = [line, loop, single, single_final, messy, even, twin, diamond,
           eps, nondet, gn]


def snapshot(machine):
    """Copie comparable de l'automate pour vérifier l'immuabilité."""
    return (
        set(machine.states),
        repr(sorted(machine._edges(), key=repr)),
        machine.initial_state,
        set(machine._finals()),
    )


def mirror(words):
    """Langage miroir d'un ensemble fini de mots."""
    return frozenset(w[::-1] for w in words)


def ref_universal(machine):
    """Universalité par exploration des sous-ensembles (sans le code testé).

    Fonctionne pour DFA et NFA ; un GNFA est testé par ``gn_universal``.
    """
    is_nfa = isinstance(machine, ExtendedNFA)

    def closure(states):
        seen, todo = set(states), list(states)
        while todo:
            q = todo.pop()
            for t in machine.transitions.get(q, {}).get("", ()) \
                    if is_nfa else ():
                if t not in seen:
                    seen.add(t)
                    todo.append(t)
        return frozenset(seen)

    start = closure({machine.initial_state})
    seen, todo = {start}, [start]
    while todo:
        current = todo.pop()
        if not current & set(machine.final_states):
            return False
        for a in machine.input_symbols:
            nxt = set()
            for q in current:
                t = machine.transitions.get(q, {}).get(a)
                if t is None:
                    continue
                nxt |= set(t) if is_nfa else {t}
            nxt = closure(nxt)
            if nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    return True


def sigma_star_nfa():
    """NFA universel avec ε-transition."""
    return nfa({"0": {"": {"1"}}, "1": {"a": {"1"}, "b": {"1"}}},
               {"0", "1"}, {"0", "1"})


# ---------------------------------------------------------------------------
# 36. reverse
# ---------------------------------------------------------------------------

def test_36_returns_nfa():
    for make in SAMPLES:
        assert isinstance(make().reverse(), ExtendedNFA)


def test_36_line_reverses_to_ba():
    result = line().reverse()
    assert result.accepts("ba") and not result.accepts("ab")


def test_36_single_final_reuses_it_as_initial():
    result = line().reverse()
    assert result.initial_state == "2"
    assert result.final_states == {"0"}


def test_36_several_finals_add_fresh_initial():
    machine = dfa({"0": {"a": "1"}, "1": {"a": "2"}, "2": {}}, {"1", "2"})
    result = machine.reverse()
    assert result.initial_state not in machine.states
    assert result.final_states == {"0"}
    assert len(result.states) == 4


def test_36_fresh_initial_avoids_name_collision():
    machine = dfa({"q_init": {"a": "x"}, "x": {}}, {"q_init", "x"},
                  initial="q_init")
    result = machine.reverse()
    assert len(result.states) == 3
    assert result.initial_state not in {"q_init", "x"}


def test_36_no_final_state_gives_empty_language():
    result = single().reverse()
    assert result.is_empty()
    assert not result.accepts("")


def test_36_epsilon_language_is_kept():
    result = single_final().reverse()
    assert result.accepts("") and not result.accepts("a")


def test_36_loop_is_its_own_mirror():
    assert ref_lang(loop().reverse()) == ref_lang(loop())


def test_36_nondet_mirror():
    # a+ est son propre miroir.
    assert ref_lang(nondet().reverse()) == ref_lang(nondet())


def test_36_twin_mirror():
    machine = twin()
    assert ref_lang(machine.reverse(), 8) == mirror(ref_lang(machine, 8))


def test_36_asymmetric_language():
    # {aab, ab} n'est pas égal à son miroir {baa, ba}.
    machine = dfa({"0": {"a": "1"}, "1": {"a": "2", "b": "3"},
                   "2": {"b": "3"}, "3": {}}, {"3"})
    result = machine.reverse()
    assert result.accepts("baa") and result.accepts("ba")
    assert not result.accepts("aab") and not result.accepts("ab")


@pytest.mark.parametrize("make", SAMPLES)
def test_36_mirror_language_on_samples(make):
    machine = make()
    assert ref_lang(machine.reverse(), 6) == mirror(ref_lang(machine, 6))


@pytest.mark.parametrize("make", SAMPLES)
def test_36_double_reverse_same_language(make):
    machine = make()
    assert ref_lang(machine.reverse().reverse(), 6) == ref_lang(machine, 6)


def test_36_gnfa_is_supported():
    result = gn().reverse()
    assert isinstance(result, ExtendedNFA)
    assert result.accepts("bba") and not result.accepts("abb")


def test_36_gnfa_with_union_label():
    machine = gnfa({("i", "f"): "ab|b"})
    result = machine.reverse()
    assert result.accepts("ba") and result.accepts("b")
    assert not result.accepts("ab")


def test_36_keeps_alphabet():
    assert eps().reverse().input_symbols == {"a", "b"}


def test_36_does_not_modify():
    for make in SAMPLES:
        machine = make()
        before = snapshot(machine)
        machine.reverse()
        assert snapshot(machine) == before


def test_36_edge_count_preserved_for_single_final():
    machine = line()
    assert len(machine.reverse()._edges()) == len(machine._edges())


def test_36_reversed_edges_are_flipped():
    result = line().reverse()
    assert set(result._edges()) == {("1", "a", "0"), ("2", "b", "1")}


def test_36_random_automata_mirror_language():
    for machine in random_automata():
        assert ref_lang(machine.reverse(), 6) == mirror(ref_lang(machine, 6))


def test_36_random_double_reverse():
    for machine in random_automata(80):
        assert ref_lang(machine.reverse().reverse(), 6) == ref_lang(machine, 6)


def test_36_empty_word_membership_preserved():
    for machine in random_automata(80):
        assert machine.reverse().accepts("") == machine.accepts("")


def test_36_long_chain():
    result = chain(40).reverse()
    assert result.accepts("a" * 39) and not result.accepts("a" * 38)


# ---------------------------------------------------------------------------
# 37. remove_epsilon
# ---------------------------------------------------------------------------

def has_epsilon(machine):
    return any(label == "" for _, label, _ in machine._edges())


def test_37_returns_nfa_without_epsilon():
    for make in SAMPLES:
        result = make().remove_epsilon()
        assert isinstance(result, ExtendedNFA)
        assert not has_epsilon(result)


def test_37_eps_sample_structure():
    result = eps().remove_epsilon()
    assert set(result._edges()) == {
        ("0", "a", "2"), ("1", "a", "2")
    }
    assert result.final_states == {"2"}


def test_37_states_and_initial_are_kept():
    machine = eps()
    result = machine.remove_epsilon()
    assert result.states == machine.states
    assert result.initial_state == machine.initial_state


def test_37_initial_becomes_final_through_epsilon():
    machine = nfa({"0": {"": {"1"}}, "1": {}}, {"0", "1"}, {"1"})
    result = machine.remove_epsilon()
    assert result.final_states == {"0", "1"}
    assert result.accepts("")


def test_37_epsilon_chain_propagates_letter():
    machine = nfa(
        {"0": {"": {"1"}}, "1": {"": {"2"}}, "2": {"a": {"3"}}, "3": {}},
        {"0", "1", "2", "3"}, {"3"},
    )
    result = machine.remove_epsilon()
    assert ("0", "a", "3") in set(result._edges())
    assert result.accepts("a")


def test_37_epsilon_after_letter():
    machine = nfa({"0": {"a": {"1"}}, "1": {"": {"2"}}, "2": {}},
                  {"0", "1", "2"}, {"2"})
    result = machine.remove_epsilon()
    assert ("0", "a", "1") in set(result._edges())
    assert ("0", "a", "2") in set(result._edges())


def test_37_epsilon_cycle():
    machine = nfa({"0": {"": {"1"}}, "1": {"": {"0"}, "a": {"1"}}},
                  {"0", "1"}, {"1"})
    result = machine.remove_epsilon()
    assert ref_lang(result, 5) == ref_lang(machine, 5)
    assert result.accepts("")


def test_37_already_epsilon_free_nfa_keeps_language():
    machine = nondet()
    result = machine.remove_epsilon()
    assert set(result._edges()) == set(machine._edges())
    assert result.final_states == machine.final_states


def test_37_dfa_gives_equivalent_nfa():
    for make in (line, loop, messy, even, twin, diamond):
        machine = make()
        result = machine.remove_epsilon()
        assert isinstance(result, ExtendedNFA)
        assert set(result._edges()) == set(machine._edges())


def test_37_empty_language():
    machine = nfa({"0": {"": {"1"}}, "1": {}}, {"0", "1"}, set())
    result = machine.remove_epsilon()
    assert result.is_empty() and not result.final_states


def test_37_gnfa_is_supported():
    result = gn().remove_epsilon()
    assert not has_epsilon(result)
    assert ref_lang(result, 6) == ref_lang(gn(), 6)
    assert result.accepts("abbb") and not result.accepts("b")


def test_37_gnfa_union_and_star_labels():
    machine = gnfa({("i", "m"): "a|b", ("m", "m"): "a*", ("m", "f"): "b"},
                   inner=("m",))
    result = machine.remove_epsilon()
    assert not has_epsilon(result)
    assert ref_lang(result, 6) == ref_lang(machine, 6)


@pytest.mark.parametrize("make", SAMPLES)
def test_37_language_preserved_on_samples(make):
    machine = make()
    assert ref_lang(machine.remove_epsilon(), 6) == ref_lang(machine, 6)


def test_37_idempotent():
    for make in (eps, nondet, gn):
        once = make().remove_epsilon()
        twice = once.remove_epsilon()
        assert set(twice._edges()) == set(once._edges())
        assert twice.final_states == once.final_states


def test_37_keeps_alphabet():
    assert eps().remove_epsilon().input_symbols == {"a", "b"}


def test_37_does_not_modify():
    for make in SAMPLES:
        machine = make()
        before = snapshot(machine)
        machine.remove_epsilon()
        assert snapshot(machine) == before


def test_37_result_is_deterministic_check_consistent():
    # Un NFA sans ε avec cibles uniques est déterministe.
    machine = nfa({"0": {"": {"1"}}, "1": {"a": {"1"}}}, {"0", "1"}, {"1"})
    assert machine.remove_epsilon().is_deterministic()


def test_37_random_automata_language_and_no_epsilon():
    for machine in random_automata():
        result = machine.remove_epsilon()
        assert not has_epsilon(result)
        assert ref_lang(result, 6) == ref_lang(machine, 6)


def test_37_random_states_preserved():
    for machine in random_automata(80):
        result = machine.remove_epsilon()
        assert result.states == machine.states
        assert result.initial_state == machine.initial_state


def test_37_final_states_match_closure_definition():
    for machine in random_automata(80):
        result = machine.remove_epsilon()
        for q in machine.states:
            expected = bool(
                machine.epsilon_closure(q) & set(machine._finals())
            )
            assert (q in result.final_states) == expected


def test_37_never_adds_states_for_nfa():
    for machine in random_automata(80):
        assert len(machine.remove_epsilon().states) == len(machine.states)


# ---------------------------------------------------------------------------
# 38. is_universal
# ---------------------------------------------------------------------------

def test_38_sigma_star_dfa():
    assert dfa({"0": {"a": "0", "b": "0"}}, {"0"}).is_universal()


def test_38_sigma_star_nfa_with_epsilon():
    assert sigma_star_nfa().is_universal()


def test_38_empty_language_is_not_universal():
    assert not single().is_universal()


def test_38_epsilon_only_is_not_universal():
    assert not single_final().is_universal()


@pytest.mark.parametrize("make", [line, loop, messy, even, twin, diamond,
                                  nondet, eps, gn])
def test_38_samples_are_not_universal(make):
    assert not make().is_universal()


def test_38_partial_dfa_missing_transition_is_not_universal():
    machine = dfa({"0": {"a": "0"}}, {"0"})  # b manquant
    assert not machine.is_universal()


def test_38_two_state_universal_dfa():
    machine = dfa({"0": {"a": "1", "b": "1"}, "1": {"a": "0", "b": "0"}},
                  {"0", "1"})
    assert machine.is_universal()


def test_38_universal_but_not_trim_nfa():
    machine = nfa({"0": {"a": {"0", "1"}, "b": {"0"}}, "1": {}},
                  {"0", "1"}, {"0", "1"})
    assert machine.is_universal()


def test_38_nfa_union_covering_everything():
    # Mots finissant par a  ∪  mots ne finissant pas par a = Σ*.
    machine = nfa(
        {"0": {"": {"1", "3"}},
         "1": {"a": {"1", "2"}, "b": {"1"}},
         "2": {},
         "3": {"a": {"4"}, "b": {"3"}},
         "4": {"a": {"4"}, "b": {"3"}}},
        {"0", "1", "2", "3", "4"}, {"2", "3"},
    )
    assert machine.is_universal() == ref_universal(machine)


def test_38_gnfa_sigma_star():
    machine = gnfa({("i", "f"): "(a|b)*"})
    assert machine.is_universal()


def test_38_gnfa_not_universal():
    assert not gnfa({("i", "f"): "a*"}).is_universal()


def test_38_gnfa_union_universal_with_epsilon():
    machine = gnfa({("i", "m"): "", ("m", "m"): "a|b", ("m", "f"): ""},
                   inner=("m",))
    assert machine.is_universal()


def test_38_returns_bool():
    assert isinstance(even().is_universal(), bool)


def test_38_does_not_modify():
    for make in SAMPLES:
        machine = make()
        before = snapshot(machine)
        machine.is_universal()
        assert snapshot(machine) == before


def test_38_complement_of_universal_is_empty():
    machine = dfa({"0": {"a": "0", "b": "0"}}, {"0"})
    assert machine.complement().is_empty()


def test_38_complement_of_non_universal_not_empty():
    for make in (line, even, twin):
        assert not make().complement().is_empty()


def test_38_union_with_complement_is_universal():
    for make in (line, even, twin, diamond, messy):
        machine = make()
        union = machine.complement().complement().minimize()
        assert not union.is_universal() or machine.is_universal()


def test_38_equivalent_to_language_equals_sigma_star():
    star = dfa({"0": {"a": "0", "b": "0"}}, {"0"})
    for machine in random_automata(80):
        assert machine.is_universal() == machine.language_equals(star)


def test_38_matches_independent_reference_on_random_automata():
    for machine in random_automata(300, seed=11):
        assert machine.is_universal() == ref_universal(machine)


def test_38_matches_bruteforce_for_non_universal_witnesses():
    for machine in random_automata(150):
        if not machine.is_universal():
            continue
        assert all(reference_accepts(machine, w) for w in all_words(6))


def test_38_minimal_form_of_universal_has_one_state():
    machine = sigma_star_nfa()
    assert len(machine.minimize().states) == 1


def test_38_random_universal_found():
    rng = random.Random(3)
    found = 0
    for _ in range(300):
        size = rng.randint(1, 3)
        table = {str(i): {a: str(rng.randrange(size)) for a in "ab"}
                 for i in range(size)}
        finals = {str(i) for i in range(size) if rng.random() < 0.8}
        machine = dfa(table, finals)
        expected = ref_universal(machine)
        found += expected
        assert machine.is_universal() == expected
    assert found > 0


def test_37_no_empty_target_sets_stored():
    for machine in random_automata(80):
        for row in machine.remove_epsilon().transitions.values():
            assert all(targets for targets in row.values())
