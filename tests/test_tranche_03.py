"""Tranche 3 : algorithmes n°21 à 30, au moins 15 tests chacun."""

import random

import pytest

from automata_samples import (
    all_words, chain, closure_reference, diamond, dfa, eps, even, gn, gnfa,
    line, loop, messy, nfa, nondet, random_automata, ref_lang, rename,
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


def complete_dfa():
    """DFA complet à deux états : mots terminés par a."""
    return dfa({"0": {"a": "1", "b": "0"}, "1": {"a": "1", "b": "0"}}, {"1"})


def redundant():
    """Les états 1 et 2 sont équivalents ; 0 est distinct."""
    return dfa({"0": {"a": "1"}, "1": {"a": "2"}, "2": {"a": "1"}},
               {"1", "2"})


def dfa_of(language_automata):
    """Automates DFA parmi un jeu aléatoire."""
    return [m for m in language_automata if isinstance(m, ExtendedDFA)]


SAMPLES = [line, loop, single, single_final, messy, even, twin, diamond,
           eps, nondet, gn]


# ---------------------------------------------------------------------------
# 21. Complétion
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "make, size",
    [(line, 4), (loop, 2), (single, 2), (messy, 5), (even, 3), (twin, 5),
     (diamond, 5), (nondet, 3), (eps, 5)],
)
def test_21_adds_exactly_one_sink(make, size):
    assert len(make().complete().states) == size


def test_21_result_is_complete():
    for make in (line, loop, single, messy, even, twin, diamond, eps,
                 nondet):
        assert make().complete().is_complete()


def test_21_already_complete_adds_nothing():
    assert complete_dfa().complete().states == {"0", "1"}


def test_21_already_complete_returns_a_new_object():
    machine = complete_dfa()
    assert machine.complete() is not machine


def test_21_idempotent():
    full = line().complete()
    assert full.complete().states == full.states


def test_21_sink_name_conflict():
    machine = dfa({"puits": {}}, set(), initial="puits")
    assert machine.complete().states == {"puits", "puits'"}


def test_21_sink_name_double_conflict():
    machine = dfa({"puits": {}, "puits'": {}}, set(), initial="puits")
    assert len(machine.complete().states) == 3


def test_21_sink_is_not_final():
    result = line().complete()
    assert result.final_states == {"2"}


def test_21_sink_loops_on_every_symbol():
    result = line().complete()
    assert result.transitions["puits"] == {"a": "puits", "b": "puits"}


def test_21_missing_transitions_go_to_sink():
    result = messy().complete()
    assert result.transitions["1"] == {"a": "puits", "b": "puits"}
    assert result.transitions["0"] == {"a": "1", "b": "p"}


def test_21_existing_transitions_are_kept():
    result = twin().complete()
    assert result.transitions["1"]["a"] == "0"
    assert result.transitions["1"]["b"] == "2"


def test_21_initial_state_is_kept():
    for make in (line, messy, nondet):
        machine = make()
        assert machine.complete().initial_state == machine.initial_state


def test_21_nfa_transitions():
    result = nondet().complete()
    assert result.transitions["0"] == {"a": {"0", "1"}, "b": {"puits"}}
    assert result.transitions["1"] == {"a": {"puits"}, "b": {"puits"}}


def test_21_nfa_keeps_epsilon_transitions():
    assert "" in eps().complete().transitions["0"]


def test_21_same_class():
    assert isinstance(line().complete(), ExtendedDFA)
    assert isinstance(nondet().complete(), ExtendedNFA)


def test_21_gnfa_is_refused():
    with pytest.raises(NotImplementedError):
        gn().complete()


def test_21_preserves_language_on_samples():
    for make in SAMPLES[:-1]:
        machine = make()
        assert ref_lang(machine.complete()) == ref_lang(machine)


def test_21_preserves_language_on_random_automata():
    for machine in random_automata():
        full = machine.complete()
        assert full.is_complete()
        assert ref_lang(full) == ref_lang(machine)


def test_21_state_count_on_random_automata():
    for machine in random_automata():
        extra = 0 if machine.is_complete() else 1
        assert len(machine.complete().states) == len(machine.states) + extra


def test_21_does_not_modify_automaton():
    machine = messy()
    before = snapshot(machine)
    machine.complete()
    assert snapshot(machine) == before


# ---------------------------------------------------------------------------
# 22. Complément
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("make", SAMPLES)
def test_22_complement_inverts_every_short_word(make):
    machine = make()
    other = machine.complement()
    for word in all_words(5):
        assert other.accepts(word) != machine.accepts(word)


def test_22_empty_language_gives_everything():
    other = single().complement()
    assert all(other.accepts(w) for w in all_words(4))


def test_22_epsilon_language_gives_non_empty_words():
    other = single_final().complement()
    assert not other.accepts("")
    assert other.accepts("a") and other.accepts("ab")


def test_22_complement_of_everything_is_empty():
    everything = single().complement()
    assert everything.complement().is_empty()


def test_22_result_is_a_complete_dfa():
    for make in SAMPLES:
        result = make().complement()
        assert isinstance(result, ExtendedDFA)
        assert result.is_complete()


def test_22_alphabet_is_kept():
    for make in SAMPLES:
        machine = make()
        assert machine.complement().input_symbols == machine.input_symbols


def test_22_dfa_swaps_finals_after_completion():
    result = line().complement()
    assert result.final_states == {"0", "1", "puits"}


def test_22_dfa_state_count():
    assert len(line().complement().states) == 4
    assert len(complete_dfa().complement().states) == 2


def test_22_complete_dfa_keeps_state_names():
    assert complete_dfa().complement().states == {"0", "1"}


def test_22_nondeterministic_input_gives_integer_states():
    result = nondet().complement()
    assert all(isinstance(q, int) for q in result.states)
    assert result.initial_state == 0


def test_22_gnfa_input():
    other = gn().complement()
    assert other.accepts("") and other.accepts("b")
    assert not other.accepts("abb")


def test_22_double_complement_is_equivalent():
    for make in SAMPLES:
        machine = make()
        for word in all_words(5):
            assert machine.complement().complement().accepts(word) == (
                machine.accepts(word)
            )


def test_22_complement_and_original_are_disjoint():
    for make in SAMPLES:
        machine = make()
        assert machine.language_disjoint(machine.complement())


def test_22_original_and_complement_cover_everything():
    for make in SAMPLES:
        machine = make()
        assert machine.complement().complement().language_equals(machine)


def test_22_minify_option_keeps_the_language():
    machine = line()
    small = machine.complement(minify=True)
    for word in all_words(4):
        assert small.accepts(word) != machine.accepts(word)


def test_22_retain_names_option_is_accepted():
    machine = line()
    small = machine.complement(retain_names=True, minify=True)
    for word in all_words(4):
        assert small.accepts(word) != machine.accepts(word)


def test_22_complement_on_random_automata():
    for machine in random_automata():
        other = machine.complement()
        for word in all_words(4):
            assert other.accepts(word) != machine.accepts(word)


def test_22_does_not_modify_automaton():
    machine = messy()
    before = snapshot(machine)
    machine.complement()
    assert snapshot(machine) == before


# ---------------------------------------------------------------------------
# 23. Produit cartésien
# ---------------------------------------------------------------------------

def test_23_intersection_of_two_dfa():
    result = loop().product(even())
    assert result.accepts("aa") and result.accepts("")
    assert not result.accepts("a")


def test_23_states_are_pairs():
    assert loop().product(even()).states == {("0", "0"), ("0", "1")}


def test_23_initial_state_is_the_pair_of_initial_states():
    assert loop().product(even()).initial_state == ("0", "0")


def test_23_final_states():
    assert loop().product(even()).final_states == {("0", "0")}


def test_23_only_accessible_pairs_are_built():
    assert even().product(even()).states == {("0", "0"), ("1", "1")}


def test_23_diamond_with_itself():
    assert len(diamond().product(diamond()).states) == 4


def test_23_disjoint_languages_give_empty_product():
    assert line().product(messy()).is_empty()


def test_23_product_with_empty_language():
    assert loop().product(single()).is_empty()


def test_23_product_with_epsilon_language():
    result = loop().product(single_final())
    assert result.accepts("") and not result.accepts("a")


def test_23_dfa_with_dfa_gives_dfa():
    assert isinstance(loop().product(even()), ExtendedDFA)


def test_23_dfa_with_nfa_gives_nfa():
    result = loop().product(nondet())
    assert isinstance(result, ExtendedNFA)
    assert result.accepts("a") and not result.accepts("")


def test_23_nfa_with_nfa_with_epsilon():
    result = eps().product(eps())
    assert ref_lang(result) == {"a"}


def test_23_nfa_epsilon_with_dfa():
    result = eps().product(loop())
    assert ref_lang(result) == {"a"}


def test_23_different_alphabets():
    only_a = dfa({"0": {"a": "0"}}, {"0"}, symbols="a")
    only_b = dfa({"0": {"b": "0"}}, {"0"}, symbols="b")
    result = only_a.product(only_b)
    assert result.input_symbols == {"a", "b"}
    assert ref_lang(result) == {""}


def test_23_gnfa_is_refused():
    with pytest.raises(NotImplementedError):
        gn().product(line())
    with pytest.raises(NotImplementedError):
        line().product(gn())


def test_23_commutative_on_languages():
    for first in (line, loop, even, diamond, twin, messy, nondet):
        for second in (line, loop, even, diamond, twin, messy, nondet):
            assert ref_lang(first().product(second())) == ref_lang(
                second().product(first())
            )


def test_23_equals_intersection_of_languages_on_random_pairs():
    machines = random_automata(60)
    for first, second in zip(machines, machines[1:]):
        expected = ref_lang(first) & ref_lang(second)
        assert ref_lang(first.product(second)) == expected


def test_23_idempotent_on_languages():
    for machine in random_automata(60):
        assert ref_lang(machine.product(machine)) == ref_lang(machine)


def test_23_does_not_modify_operands():
    left, right = messy(), even()
    before = (snapshot(left), snapshot(right))
    left.product(right)
    assert (snapshot(left), snapshot(right)) == before


# ---------------------------------------------------------------------------
# 24. Inclusion de langages
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "first, second, expected",
    [(even, loop, True), (loop, even, False), (single, line, True),
     (line, single, False), (eps, nondet, True), (nondet, eps, False),
     (line, gn, True), (gn, line, False), (single_final, loop, True),
     (loop, single_final, False), (diamond, diamond, True),
     (messy, loop, True), (twin, even, False)],
)
def test_24_known_inclusions(first, second, expected):
    assert first().language_subset(second()) is expected


def test_24_every_language_is_included_in_itself():
    for make in SAMPLES:
        assert make().language_subset(make())


def test_24_every_language_is_included_in_everything():
    everything = single().complement()
    for make in SAMPLES:
        assert make().language_subset(everything)


def test_24_empty_language_is_included_everywhere():
    for make in SAMPLES:
        assert single().language_subset(make())


def test_24_different_alphabets():
    only_a = dfa({"0": {"a": "1"}, "1": {}}, {"1"}, symbols="a")
    assert only_a.language_subset(loop())
    assert not loop().language_subset(only_a)


def test_24_counterexample_is_shortest():
    assert loop().language_counterexample(even()) == "a"


def test_24_counterexample_is_none_when_included():
    assert even().language_counterexample(loop()) is None


def test_24_counterexample_is_in_first_language_only():
    for first in (line, loop, even, diamond, twin, nondet, gn):
        for second in (line, loop, even, diamond, twin, nondet, gn):
            word = first().language_counterexample(second())
            if word is not None:
                assert first().accepts(word)
                assert not second().accepts(word)


@pytest.mark.parametrize(
    "first, second, expected",
    [(line, loop, True), (loop, even, False), (messy, line, True),
     (diamond, nondet, False), (single, loop, True), (single, single, True),
     (gn, line, False), (eps, nondet, False)],
)
def test_24_disjointness(first, second, expected):
    assert first().language_disjoint(second()) is expected


def test_24_matches_brute_force_on_random_pairs():
    machines = random_automata(100)
    for first, second in zip(machines, machines[1:]):
        counterexample = ref_lang(first, 7) - ref_lang(second, 7)
        if first.language_subset(second):
            assert not counterexample
        else:
            word = first.language_counterexample(second)
            assert first.accepts(word) and not second.accepts(word)


def test_24_counterexample_is_the_shortest_on_random_pairs():
    machines = random_automata(100)
    for first, second in zip(machines, machines[1:]):
        word = first.language_counterexample(second)
        if word is not None:
            shorter = [
                w for w in all_words(len(word) - 1)
                if first.accepts(w) and not second.accepts(w)
            ] if word else []
            assert not shorter


def test_24_transitivity_on_samples():
    machines = [make() for make in SAMPLES]
    for a in machines:
        for b in machines:
            for c in machines:
                if a.language_subset(b) and b.language_subset(c):
                    assert a.language_subset(c)


def test_24_inclusion_is_consistent_with_product():
    machines = random_automata(60)
    for first, second in zip(machines, machines[1:]):
        if first.language_subset(second):
            assert first.product(second).language_equals(first)


def test_24_does_not_modify_operands():
    left, right = messy(), even()
    before = (snapshot(left), snapshot(right))
    left.language_subset(right)
    left.language_disjoint(right)
    assert (snapshot(left), snapshot(right)) == before


# ---------------------------------------------------------------------------
# 25. Égalité de langages
# ---------------------------------------------------------------------------

def test_25_reflexive():
    for make in SAMPLES:
        assert make().language_equals(make())


def test_25_dfa_and_nfa_with_same_language():
    machine = dfa({"0": {"a": "1"}, "1": {}}, {"1"})
    assert eps().language_equals(machine)


def test_25_different_languages():
    assert not loop().language_equals(even())
    assert not line().language_equals(diamond())


def test_25_empty_language_versus_epsilon_language():
    assert not single().language_equals(single_final())


def test_25_gnfa_and_single_label_gnfa():
    assert gn().language_equals(gnfa({("i", "f"): "ab*"}))


def test_25_gnfa_and_dfa():
    assert gnfa({("i", "f"): "ab"}).language_equals(line())


def test_25_different_alphabets_same_language():
    only_a = dfa({"0": {"a": "0"}}, {"0"}, symbols="a")
    assert only_a.language_equals(loop())


def test_25_symmetric():
    for first in (line, loop, even, diamond, twin, nondet):
        for second in (line, loop, even, diamond, twin, nondet):
            assert first().language_equals(second()) == (
                second().language_equals(first())
            )


def test_25_trim_keeps_the_language():
    for machine in random_automata():
        assert machine.trim().language_equals(machine)


def test_25_complete_keeps_the_language():
    for machine in random_automata():
        assert machine.complete().language_equals(machine)


def test_25_is_equivalent_is_a_synonym():
    assert eps().is_equivalent(dfa({"0": {"a": "1"}, "1": {}}, {"1"}))
    assert not loop().is_equivalent(even())


def test_25_distinguishing_word_shortest():
    assert loop().distinguishing_word(even()) == "a"
    assert line().distinguishing_word(diamond()) == "aa"


def test_25_distinguishing_word_none_when_equal():
    assert eps().distinguishing_word(
        dfa({"0": {"a": "1"}, "1": {}}, {"1"})
    ) is None


def test_25_distinguishing_word_separates_the_languages():
    for first in (line, loop, even, diamond, twin, nondet, gn):
        for second in (line, loop, even, diamond, twin, nondet, gn):
            word = first().distinguishing_word(second())
            if word is not None:
                assert first().accepts(word) != second().accepts(word)


def test_25_distinguishing_word_is_symmetric_in_length():
    machines = random_automata(80)
    for first, second in zip(machines, machines[1:]):
        one = first.distinguishing_word(second)
        two = second.distinguishing_word(first)
        assert (one is None) == (two is None)
        if one is not None:
            assert len(one) == len(two)


def test_25_equality_matches_brute_force_on_random_pairs():
    machines = random_automata(100)
    for first, second in zip(machines, machines[1:]):
        if first.language_equals(second):
            assert ref_lang(first, 7) == ref_lang(second, 7)
        else:
            word = first.distinguishing_word(second)
            assert first.accepts(word) != second.accepts(word)


def test_25_distinguishing_word_is_shortest_on_random_pairs():
    machines = random_automata(100)
    for first, second in zip(machines, machines[1:]):
        word = first.distinguishing_word(second)
        if word:
            assert all(
                first.accepts(w) == second.accepts(w)
                for w in all_words(len(word) - 1)
            )


def test_25_complement_is_never_equal():
    for make in SAMPLES:
        machine = make()
        assert not machine.language_equals(machine.complement())


def test_25_does_not_modify_operands():
    left, right = messy(), even()
    before = (snapshot(left), snapshot(right))
    left.language_equals(right)
    left.distinguishing_word(right)
    assert (snapshot(left), snapshot(right)) == before


# ---------------------------------------------------------------------------
# 26. Isomorphisme
# ---------------------------------------------------------------------------

def test_26_renamed_dfa():
    other = dfa({"s": {"a": "t"}, "t": {"a": "s"}}, {"s"}, initial="s")
    assert even().is_isomorphic(other)


def test_26_reflexive():
    for make in SAMPLES:
        assert make().is_isomorphic(make())


def test_26_symmetric():
    first = even()
    second = dfa({"x": {"a": "y"}, "y": {"a": "x"}}, {"x"}, initial="x")
    assert first.is_isomorphic(second) and second.is_isomorphic(first)


def test_26_different_number_of_states():
    assert not loop().is_isomorphic(even())


def test_26_different_final_states():
    other = dfa({"0": {"a": "1"}, "1": {"a": "0"}}, {"1"})
    assert not even().is_isomorphic(other)


def test_26_different_initial_state():
    other = dfa({"0": {"a": "1"}, "1": {"a": "0"}}, {"0"}, initial="1")
    assert not even().is_isomorphic(other)


def test_26_different_labels():
    other = dfa({"0": {"b": "1"}, "1": {"b": "0"}}, {"0"})
    assert not even().is_isomorphic(other)


def test_26_different_alphabets():
    other = dfa({"0": {"a": "1"}, "1": {"a": "0"}}, {"0"}, symbols="a")
    assert not even().is_isomorphic(other)


def test_26_equivalent_but_not_isomorphic():
    twice = dfa({"0": {"a": "1"}, "1": {"a": "0"}}, {"0", "1"})
    assert twice.language_equals(loop())
    assert not twice.is_isomorphic(loop())


def test_26_unreachable_states_must_match_too():
    first = dfa({"0": {}, "1": {"a": "1"}}, {"0"})
    second = dfa({"0": {}, "1": {}}, {"0"})
    assert not first.is_isomorphic(second)


def test_26_unreachable_states_renamed():
    first = dfa({"0": {}, "1": {"a": "1"}}, {"0"})
    second = dfa({"p": {}, "q": {"a": "q"}}, {"p"}, initial="p")
    assert first.is_isomorphic(second)


def test_26_nfa_with_epsilon():
    names = {"0": "x", "1": "y", "2": "z", "3": "w"}
    assert eps().is_isomorphic(rename(eps(), names))


def test_26_nfa_extra_transition():
    other = nfa(
        {"0": {"": {"1"}}, "1": {"": {"0"}, "a": {"2"}, "b": {"2"}}},
        {"0", "1", "2", "3"}, {"2"},
    )
    assert not eps().is_isomorphic(other)


def test_26_gnfa_renamed_inner_state():
    other = rename(gn(), {"i": "i", "f": "f", "m": "x", "d": "y"})
    assert gn().is_isomorphic(other)


def test_26_gnfa_different_label():
    other = gnfa(
        {("i", "m"): "b", ("m", "m"): "b", ("m", "f"): "", ("i", "d"): "b"},
        inner=("m", "d"),
    )
    assert not gn().is_isomorphic(other)


def test_26_labelled_graph_comparison_across_types():
    as_nfa = nfa({"0": {"a": {"1"}}, "1": {"b": {"2"}}, "2": {}},
                 {"0", "1", "2"}, {"2"})
    assert line().is_isomorphic(as_nfa)


def test_26_random_renaming_is_always_isomorphic():
    rng = random.Random(7)
    for machine in random_automata():
        assert machine.is_isomorphic(shuffled_names(machine, rng))


def test_26_matches_brute_force_on_mutated_copies():
    rng = random.Random(11)
    for machine in random_automata(120):
        copy = shuffled_names(machine, rng)
        victim = rng.choice(sorted(copy.states, key=repr))
        mutated = rename(copy, {q: q for q in copy.states})
        flipped = set(mutated.final_states) ^ {victim}
        mutated = type(mutated)(**{
            **{k: getattr(mutated, k) for k in (
                "states", "input_symbols", "transitions", "initial_state")},
            "final_states": flipped,
            **({"allow_partial": True}
               if isinstance(mutated, ExtendedDFA) else {}),
        })
        assert machine.is_isomorphic(mutated) == reference_isomorphic(
            machine, mutated
        )


def test_26_matches_brute_force_on_random_pairs():
    machines = random_automata(150)
    for first, second in zip(machines, machines[1:]):
        assert first.is_isomorphic(second) == reference_isomorphic(
            first, second
        )


def test_26_ring_of_one_hundred_states():
    size = 100
    first = dfa({str(i): {"a": str((i + 1) % size)} for i in range(size)},
                {"0"})
    second = dfa({f"q{i}": {"a": f"q{(i + 1) % size}"}
                  for i in range(size)}, {"q7"}, initial="q7")
    assert first.is_isomorphic(second)


def test_26_does_not_modify_operands():
    left, right = messy(), even()
    before = (snapshot(left), snapshot(right))
    left.is_isomorphic(right)
    assert (snapshot(left), snapshot(right)) == before


# ---------------------------------------------------------------------------
# 27. Langage préfixe-clos
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "make, expected",
    [(loop, True), (line, False), (single, True), (single_final, True),
     (even, False), (nondet, False), (eps, False), (gn, False),
     (messy, False), (twin, False), (diamond, False), (complete_dfa, False)],
)
def test_27_known_automata(make, expected):
    assert make().is_prefix_closed() is expected


def test_27_all_states_final():
    machine = dfa({"0": {"a": "1", "b": "1"}, "1": {"a": "1", "b": "1"}},
                  {"0", "1"})
    assert machine.is_prefix_closed()


def test_27_useless_non_final_sink_is_allowed():
    machine = dfa({"0": {"a": "0", "b": "s"}, "s": {"a": "s", "b": "s"}},
                  {"0"})
    assert machine.is_prefix_closed()


def test_27_non_final_useful_state():
    machine = dfa({"0": {"a": "1"}, "1": {"a": "2"}, "2": {}}, {"0", "2"})
    assert not machine.is_prefix_closed()


def test_27_epsilon_missing():
    machine = dfa({"0": {"a": "1"}, "1": {"a": "1"}}, {"1"})
    assert not machine.is_prefix_closed()


def test_27_unreachable_non_final_state_is_ignored():
    machine = dfa({"0": {"a": "0"}, "1": {"a": "0"}}, {"0"})
    assert machine.is_prefix_closed()


def test_27_nfa_closed():
    machine = nfa({"0": {"a": {"0"}, "": {"0"}}}, {"0"}, {"0"})
    assert machine.is_prefix_closed()


def test_27_gnfa_star_is_closed():
    assert gnfa({("i", "f"): "a*"}).is_prefix_closed()


def test_27_gnfa_word_is_not_closed():
    assert not gnfa({("i", "f"): "ab"}).is_prefix_closed()


def test_27_gnfa_empty_language():
    assert gnfa({}).is_prefix_closed()


def test_27_equivalent_to_sublanguage_equality_on_random_automata():
    for machine in random_automata():
        closed = machine.is_prefix_closed()
        assert closed == machine.prefix_closed_sublanguage().language_equals(
            machine
        )


def test_27_closed_languages_contain_all_prefixes():
    for machine in random_automata():
        if machine.is_prefix_closed():
            accepted = ref_lang(machine, 6)
            for word in accepted:
                assert all(word[:i] in accepted for i in range(len(word)))


def test_27_not_closed_has_a_witness_when_short():
    for machine in random_automata():
        accepted = ref_lang(machine, 6)
        violation = any(
            word[:i] not in accepted
            for word in accepted for i in range(len(word))
        )
        if violation:
            assert not machine.is_prefix_closed()


def test_27_invariant_by_trim_and_complete():
    for machine in random_automata(80):
        expected = machine.is_prefix_closed()
        assert machine.trim().is_prefix_closed() == expected
        assert machine.complete().is_prefix_closed() == expected


def test_27_returns_bool():
    assert isinstance(loop().is_prefix_closed(), bool)


def test_27_does_not_modify_automaton():
    machine = nondet()
    before = snapshot(machine)
    machine.is_prefix_closed()
    assert snapshot(machine) == before


# ---------------------------------------------------------------------------
# 28. Plus grand sous-langage préfixe-clos
# ---------------------------------------------------------------------------

def abc_dfa():
    """Langage {ε, a, aba} : ab est absent."""
    return dfa(
        {"0": {"a": "1"}, "1": {"b": "2"}, "2": {"a": "3"}, "3": {}},
        {"0", "1", "3"},
    )


def test_28_already_closed_is_unchanged():
    assert loop().prefix_closed_sublanguage().language_equals(loop())


@pytest.mark.parametrize("make", [line, twin, nondet, eps, messy, diamond])
def test_28_no_epsilon_gives_empty_language(make):
    assert make().prefix_closed_sublanguage().is_empty()


def test_28_keeps_only_epsilon_for_even():
    result = even().prefix_closed_sublanguage()
    assert ref_lang(result) == {""}


def test_28_cuts_after_missing_prefix():
    assert ref_lang(abc_dfa().prefix_closed_sublanguage()) == {"", "a"}


def test_28_gnfa_input():
    machine = gnfa({("i", "f"): "(ab)*|a"})
    assert ref_lang(machine.prefix_closed_sublanguage()) == {"", "a", "ab"}


def test_28_result_is_a_dfa():
    assert isinstance(abc_dfa().prefix_closed_sublanguage(), ExtendedDFA)
    assert isinstance(nondet().prefix_closed_sublanguage(), ExtendedDFA)


def test_28_result_is_prefix_closed():
    for machine in random_automata():
        assert machine.prefix_closed_sublanguage().is_prefix_closed()


def test_28_result_is_included_in_original():
    for machine in random_automata():
        assert machine.prefix_closed_sublanguage().language_subset(machine)


def test_28_idempotent():
    for machine in random_automata(80):
        once = machine.prefix_closed_sublanguage()
        assert once.prefix_closed_sublanguage().language_equals(once)


def test_28_exact_definition_on_random_automata():
    for machine in random_automata():
        result = machine.prefix_closed_sublanguage()
        accepted = ref_lang(machine, 5)
        for word in all_words(5):
            expected = all(
                word[:i] in accepted for i in range(len(word) + 1)
            )
            assert result.accepts(word) == expected


def test_28_maximality_on_random_automata():
    for machine in random_automata(80):
        result = ref_lang(machine.prefix_closed_sublanguage(), 5)
        accepted = ref_lang(machine, 5)
        for word in accepted:
            if all(word[:i] in accepted for i in range(len(word) + 1)):
                assert word in result


def test_28_dfa_keeps_state_names():
    result = abc_dfa().prefix_closed_sublanguage()
    assert result.states <= {"0", "1", "2", "3"}
    assert result.initial_state == "0"


def test_28_alphabet_is_kept():
    for make in (loop, line, nondet, gn):
        machine = make()
        result = machine.prefix_closed_sublanguage()
        assert result.input_symbols == machine.input_symbols


def test_28_equals_original_iff_original_is_closed():
    for machine in random_automata(80):
        same = machine.prefix_closed_sublanguage().language_equals(machine)
        assert same == machine.is_prefix_closed()


def test_28_does_not_modify_automaton():
    machine = abc_dfa()
    before = snapshot(machine)
    machine.prefix_closed_sublanguage()
    assert snapshot(machine) == before


# ---------------------------------------------------------------------------
# 29. États distinguables
# ---------------------------------------------------------------------------

def pair(*states):
    """Paire non ordonnée d'états."""
    return frozenset(states)


def test_29_final_versus_non_final():
    assert even().distinguishable_pairs() == {pair("0", "1")}


def test_29_redundant_states_are_not_distinguished():
    assert redundant().distinguishable_pairs() == {
        pair("0", "1"), pair("0", "2")
    }


def test_29_line_all_pairs():
    assert line().distinguishable_pairs() == {
        pair("0", "1"), pair("0", "2"), pair("1", "2")
    }


def test_29_messy():
    assert messy().distinguishable_pairs() == {
        pair("0", "1"), pair("1", "p"), pair("1", "x"),
        pair("0", "p"), pair("p", "x"),
    }


def test_29_single_state_has_no_pair():
    assert single().distinguishable_pairs() == frozenset()


def test_29_all_states_final_and_complete():
    machine = dfa({"0": {"a": "1", "b": "1"}, "1": {"a": "0", "b": "0"}},
                  {"0", "1"})
    assert machine.distinguishable_pairs() == frozenset()


def test_29_no_final_state():
    machine = dfa({"0": {"a": "1"}, "1": {"a": "0"}}, set())
    assert machine.distinguishable_pairs() == frozenset()


def test_29_difference_found_after_several_steps():
    machine = dfa(
        {"0": {"a": "1"}, "1": {"a": "2"}, "2": {"a": "3"}, "3": {"a": "3"},
         "4": {"a": "5"}, "5": {"a": "6"}, "6": {"a": "6"}},
        {"3", "6"},
    )
    assert pair("0", "4") in machine.distinguishable_pairs()


def test_29_sink_does_not_appear_in_the_result():
    for pair_ in line().distinguishable_pairs():
        assert "puits" not in pair_


def test_29_pairs_are_frozensets_of_two_states():
    result = twin().distinguishable_pairs()
    assert isinstance(result, frozenset)
    assert all(isinstance(p, frozenset) and len(p) == 2 for p in result)


def test_29_pairs_only_contain_existing_states():
    for machine in dfa_of(random_automata()):
        for p in machine.distinguishable_pairs():
            assert p <= frozenset(machine.states)


def test_29_nfa_is_refused():
    with pytest.raises(TypeError):
        nondet().distinguishable_pairs()


def test_29_gnfa_is_refused():
    with pytest.raises(TypeError):
        gn().distinguishable_pairs()


def test_29_matches_brute_force_on_random_dfa():
    for machine in dfa_of(random_automata(150)):
        words = list(all_words(len(machine.states) + 1))
        expected = {
            pair(p, q)
            for p in machine.states for q in machine.states
            if p != q and any(
                run_from(machine, p, w) != run_from(machine, q, w)
                for w in words
            )
        }
        assert machine.distinguishable_pairs() == expected


def test_29_final_non_final_pairs_are_always_distinguished():
    for machine in dfa_of(random_automata()):
        for p in machine.final_states:
            for q in set(machine.states) - set(machine.final_states):
                assert pair(p, q) in machine.distinguishable_pairs()


def test_29_trim_keeps_pairs_among_remaining_states():
    for machine in dfa_of(random_automata(80)):
        trimmed = machine.trim()
        full = machine.distinguishable_pairs()
        for p in trimmed.distinguishable_pairs():
            assert p in full


def test_29_long_chain():
    result = chain(60).distinguishable_pairs()
    assert len(result) == 60 * 59 // 2


def test_29_does_not_modify_automaton():
    machine = messy()
    before = snapshot(machine)
    machine.distinguishable_pairs()
    assert snapshot(machine) == before


# ---------------------------------------------------------------------------
# 30. Classes de Myhill-Nerode
# ---------------------------------------------------------------------------

def classes(*groups):
    """Partition attendue."""
    return frozenset(frozenset(g) for g in groups)


def test_30_line_has_singleton_classes():
    assert line().myhill_nerode_classes() == classes("0", "1", "2")


def test_30_redundant_states_are_merged():
    assert redundant().myhill_nerode_classes() == classes("0", ("1", "2"))


def test_30_messy():
    assert messy().myhill_nerode_classes() == classes(
        ("0", "x"), "1", "p"
    )


def test_30_single_state():
    assert single().myhill_nerode_classes() == classes("0")


def test_30_loop():
    assert loop().myhill_nerode_classes() == classes("0")


def test_30_even():
    assert even().myhill_nerode_classes() == classes("0", "1")


def test_30_all_states_equivalent():
    machine = dfa({"0": {"a": "1", "b": "1"}, "1": {"a": "0", "b": "0"}},
                  {"0", "1"})
    assert machine.myhill_nerode_classes() == classes(("0", "1"))


def test_30_unreachable_equivalent_states_are_grouped():
    machine = dfa(
        {"0": {"a": "0"}, "1": {"a": "1"}, "2": {"a": "2"}},
        {"0", "1"}, symbols="a",
    )
    assert machine.myhill_nerode_classes() == classes(("0", "1"), "2")


def test_30_returns_frozenset_of_frozensets():
    result = twin().myhill_nerode_classes()
    assert isinstance(result, frozenset)
    assert all(isinstance(c, frozenset) for c in result)


def test_30_classes_partition_the_states():
    for machine in dfa_of(random_automata()):
        result = machine.myhill_nerode_classes()
        assert set().union(*result) == set(machine.states)
        assert sum(len(c) for c in result) == len(machine.states)


def test_30_same_class_iff_not_distinguishable():
    for machine in dfa_of(random_automata()):
        result = machine.myhill_nerode_classes()
        marked = machine.distinguishable_pairs()
        for p in machine.states:
            for q in machine.states:
                same = any(p in c and q in c for c in result)
                assert same == (p == q or frozenset((p, q)) not in marked)


def test_30_states_of_a_class_accept_the_same_words():
    for machine in dfa_of(random_automata()):
        words = list(all_words(len(machine.states) + 1))
        for group in machine.myhill_nerode_classes():
            first, *others = sorted(group, key=repr)
            for other in others:
                assert all(
                    run_from(machine, first, w) == run_from(machine, other, w)
                    for w in words
                )


def test_30_states_of_different_classes_differ():
    for machine in dfa_of(random_automata(100)):
        words = list(all_words(len(machine.states) + 1))
        groups = sorted(machine.myhill_nerode_classes(), key=repr)
        for one in groups:
            for two in groups:
                if one != two:
                    p, q = sorted(one, key=repr)[0], sorted(two, key=repr)[0]
                    assert any(
                        run_from(machine, p, w) != run_from(machine, q, w)
                        for w in words
                    )


def test_30_number_of_classes_is_at_most_number_of_states():
    for machine in dfa_of(random_automata()):
        assert len(machine.myhill_nerode_classes()) <= len(machine.states)


def test_30_nfa_is_refused():
    with pytest.raises(TypeError):
        nondet().myhill_nerode_classes()


def test_30_long_chain():
    assert len(chain(40).myhill_nerode_classes()) == 40


def test_30_does_not_modify_automaton():
    machine = redundant()
    before = snapshot(machine)
    machine.myhill_nerode_classes()
    assert snapshot(machine) == before
