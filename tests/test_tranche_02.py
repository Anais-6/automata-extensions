"""Tranche 2 : algorithmes n°11 à 20, au moins 15 tests chacun."""

import pytest

from automata_samples import (
    all_words, chain, closure_reference, diamond, dfa, eps, even, gn, gnfa,
    has_nontrivial_path, line, loop, messy, nfa, nondet, random_automata,
    reference_accepts, single, single_final, twin,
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


# ---------------------------------------------------------------------------
# 11. Détection d'un cycle
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "make, expected",
    [(line, False), (loop, True), (single, False), (single_final, False),
     (messy, True), (even, True), (twin, True), (diamond, False),
     (eps, True), (nondet, True), (gn, True)],
)
def test_11_known_automata(make, expected):
    assert make().has_cycle() is expected


def test_11_self_loop_on_single_state():
    assert dfa({"0": {"a": "0"}}, set()).has_cycle()


def test_11_unreachable_cycle_counts():
    assert dfa({"0": {}, "1": {"a": "1"}}, {"0"}).has_cycle()


def test_11_two_state_cycle():
    assert dfa({"0": {"a": "1"}, "1": {"b": "0"}}, {"0"}).has_cycle()


def test_11_cycle_far_from_initial_state():
    machine = dfa(
        {"0": {"a": "1"}, "1": {"a": "2"}, "2": {"a": "3"}, "3": {"b": "2"}},
        {"3"},
    )
    assert machine.has_cycle()


def test_11_epsilon_cycle_only():
    machine = nfa({"0": {"": {"1"}}, "1": {"": {"0"}}}, {"0", "1"}, {"1"})
    assert machine.has_cycle()


def test_11_nondeterministic_dag():
    machine = nfa(
        {"0": {"a": {"1", "2"}}, "1": {"b": {"2"}}}, {"0", "1", "2"}, {"2"}
    )
    assert not machine.has_cycle()


def test_11_gnfa_without_edge():
    assert not gnfa({}).has_cycle()


def test_11_gnfa_direct_edge():
    assert not gnfa({("i", "f"): "a"}).has_cycle()


def test_11_matches_reference_on_random_automata():
    for machine in random_automata():
        reach = closure_reference(machine)
        expected = any(
            has_nontrivial_path(machine, reach, q, q) for q in machine.states
        )
        assert machine.has_cycle() == expected


def test_11_long_chain_has_no_cycle():
    assert not chain(5000).has_cycle()


def test_11_long_chain_with_back_edge():
    size = 5000
    table = {str(i): {"a": str(i + 1)} for i in range(size - 1)}
    table[str(size - 1)] = {"b": "0"}
    assert dfa(table, {"0"}).has_cycle()


def test_11_returns_bool():
    assert isinstance(line().has_cycle(), bool)


def test_11_does_not_modify_automaton():
    machine = messy()
    before = snapshot(machine)
    machine.has_cycle()
    assert snapshot(machine) == before


def test_11_gnfa_inner_loop():
    assert gnfa({("m", "m"): "a", ("i", "m"): ""}, inner=("m",)).has_cycle()


# ---------------------------------------------------------------------------
# 12. Cycle à partir d'un état
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "make, state, expected",
    [(messy, "0", True), (messy, "1", False), (messy, "p", True),
     (messy, "x", False), (loop, "0", True), (line, "0", False),
     (line, "2", False), (twin, "0", True), (twin, "2", True),
     (twin, "3", True), (diamond, "0", False), (eps, "0", True),
     (eps, "2", False), (gn, "i", True), (gn, "m", True),
     (gn, "f", False), (gn, "d", False)],
)
def test_12_known_cases(make, state, expected):
    assert make().has_cycle_from(state) is expected


def test_12_unknown_state_raises():
    with pytest.raises(ValueError):
        loop().has_cycle_from("zz")


def test_12_none_is_unknown_state():
    with pytest.raises(ValueError):
        loop().has_cycle_from(None)


def test_12_cycle_before_state_is_ignored():
    machine = dfa({"0": {"a": "0", "b": "1"}, "1": {}}, {"1"})
    assert machine.has_cycle_from("0")
    assert not machine.has_cycle_from("1")


def test_12_restricted_to_accessible_subgraph():
    assert not messy().has_cycle_from("x")
    assert messy().has_cycle()


def test_12_consistent_with_has_cycle():
    for machine in random_automata():
        assert machine.has_cycle() == any(
            machine.has_cycle_from(q) for q in machine.states
        )


def test_12_matches_reference_on_random_automata():
    for machine in random_automata():
        reach = closure_reference(machine)
        for start in machine.states:
            expected = any(
                reach[(start, q)]
                and has_nontrivial_path(machine, reach, q, q)
                for q in machine.states
            )
            assert machine.has_cycle_from(start) == expected


def test_12_from_initial_covers_accessible_cycles():
    for machine in random_automata(60):
        reach = closure_reference(machine)
        accessible = [
            q for q in machine.states if reach[(machine.initial_state, q)]
        ]
        expected = any(
            has_nontrivial_path(machine, reach, q, q) for q in accessible
        )
        assert machine.has_cycle_from(machine.initial_state) == expected


def test_12_long_chain():
    assert not chain(5000).has_cycle_from("0")


def test_12_returns_bool():
    assert isinstance(loop().has_cycle_from("0"), bool)


def test_12_does_not_modify_automaton():
    machine = twin()
    before = snapshot(machine)
    machine.has_cycle_from("0")
    assert snapshot(machine) == before


# ---------------------------------------------------------------------------
# 13. Langage vide
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "make, expected",
    [(single, True), (single_final, False), (line, False), (loop, False),
     (messy, False), (even, False), (twin, False), (diamond, False),
     (eps, False), (nondet, False), (gn, False)],
)
def test_13_known_automata(make, expected):
    assert make().is_empty() is expected


def test_13_unreachable_final_state():
    assert dfa({"0": {}, "1": {}}, {"1"}).is_empty()


def test_13_final_state_behind_sink_only():
    assert dfa({"0": {"a": "0"}, "1": {}}, {"1"}).is_empty()


def test_13_cycle_without_final_state():
    assert dfa({"0": {"a": "0"}}, set()).is_empty()


def test_13_initial_state_is_final():
    assert not dfa({"0": {"a": "1"}, "1": {}}, {"0"}).is_empty()


def test_13_nfa_final_only_via_epsilon():
    machine = nfa({"0": {"": {"1"}}}, {"0", "1"}, {"1"})
    assert not machine.is_empty()


def test_13_nfa_unreachable_final():
    machine = nfa({"0": {}, "1": {"a": {"0"}}}, {"0", "1"}, {"1"})
    assert machine.is_empty()


def test_13_gnfa_without_edge():
    assert gnfa({}).is_empty()


def test_13_gnfa_direct_edge():
    assert not gnfa({("i", "f"): "a"}).is_empty()


def test_13_gnfa_with_path():
    machine = gnfa({("i", "m"): "a", ("m", "f"): "b"}, inner=("m",))
    assert not machine.is_empty()


def test_13_matches_brute_force_on_random_automata():
    for machine in random_automata():
        accepted = any(reference_accepts(machine, w) for w in all_words(5))
        assert machine.is_empty() == (not accepted)


def test_13_empty_iff_no_useful_state():
    for machine in random_automata():
        assert machine.is_empty() == (not machine.useful_states())


def test_13_invariant_by_trim():
    for machine in random_automata():
        assert machine.trim().is_empty() == machine.is_empty()


def test_13_long_chain():
    assert not chain(5000).is_empty()


def test_13_returns_bool():
    assert isinstance(single().is_empty(), bool)


def test_13_does_not_modify_automaton():
    machine = messy()
    before = snapshot(machine)
    machine.is_empty()
    assert snapshot(machine) == before


# ---------------------------------------------------------------------------
# 14. Langage infini ou fini
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "make, expected",
    [(single, False), (single_final, False), (line, False), (loop, True),
     (messy, False), (even, True), (twin, True), (diamond, False),
     (eps, False), (nondet, True), (gn, True)],
)
def test_14_known_automata(make, expected):
    assert make().is_infinite() is expected


def test_14_is_finite_is_the_opposite():
    for make in (single, line, loop, messy, even, twin, eps, nondet, gn):
        machine = make()
        assert machine.is_finite() == (not machine.is_infinite())


def test_14_cycle_on_sink_does_not_count():
    machine = dfa(
        {"0": {"a": "1", "b": "2"}, "1": {}, "2": {"a": "2"}}, {"1"}
    )
    assert machine.is_finite()


def test_14_cycle_not_reachable_does_not_count():
    machine = dfa({"0": {"a": "1"}, "1": {}, "2": {"a": "2", "b": "1"}}, {"1"})
    assert machine.is_finite()


def test_14_cycle_not_coaccessible_does_not_count():
    machine = dfa({"0": {"a": "0"}, "1": {}}, {"1"})
    assert machine.is_empty() and machine.is_finite()


def test_14_epsilon_cycle_is_finite():
    machine = nfa(
        {"0": {"": {"1"}}, "1": {"": {"0"}, "a": {"2"}}},
        {"0", "1", "2"}, {"2"},
    )
    assert machine.is_finite()


def test_14_epsilon_cycle_next_to_letter_cycle_is_infinite():
    machine = nfa(
        {"0": {"": {"1"}}, "1": {"": {"0"}, "a": {"1"}}},
        {"0", "1"}, {"1"},
    )
    assert machine.is_infinite()


def test_14_loop_on_initial_and_final_state():
    assert dfa({"0": {"a": "0"}}, {"0"}).is_infinite()


def test_14_matches_pumping_criterion_on_random_automata():
    for machine in random_automata(100):
        size = len(machine.states)
        longer = [
            w for w in all_words(2 * size - 1) if len(w) >= size
        ]
        expected = any(reference_accepts(machine, w) for w in longer)
        assert machine.is_infinite() == expected


def test_14_invariant_by_trim():
    for machine in random_automata():
        assert machine.trim().is_infinite() == machine.is_infinite()


@pytest.mark.parametrize(
    "regex, expected",
    [("a*", True), ("(ab)*", True), ("ab|b", False), ("a", False),
     ("", False), ("a|b", False), ("(a|b)*", True), ("ab*", True)],
)
def test_14_gnfa_single_label(regex, expected):
    assert gnfa({("i", "f"): regex}).is_infinite() is expected


def test_14_gnfa_loop_with_letter():
    machine = gnfa(
        {("i", "m"): "a", ("m", "m"): "b", ("m", "f"): ""}, inner=("m",)
    )
    assert machine.is_infinite()


def test_14_gnfa_loop_with_epsilon_only():
    machine = gnfa(
        {("i", "m"): "a", ("m", "m"): "", ("m", "f"): "b"}, inner=("m",)
    )
    assert machine.is_finite()


def test_14_gnfa_without_edge_is_finite():
    assert gnfa({}).is_finite()


def test_14_long_chain_is_finite():
    assert chain(5000).is_finite()


def test_14_returns_bool():
    assert isinstance(loop().is_infinite(), bool)
    assert isinstance(loop().is_finite(), bool)


def test_14_does_not_modify_automaton():
    machine = twin()
    before = snapshot(machine)
    machine.is_infinite()
    assert snapshot(machine) == before


# ---------------------------------------------------------------------------
# 15. Reconnaissance d'un mot
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "word, expected",
    [("ab", True), ("", False), ("a", False), ("b", False), ("abb", False),
     ("aab", False), ("ba", False)],
)
def test_15_line(word, expected):
    assert line().accepts(word) is expected


@pytest.mark.parametrize(
    "word, expected",
    [("", True), ("aa", True), ("aaaa", True), ("a", False), ("aaa", False),
     ("b", False)],
)
def test_15_even(word, expected):
    assert even().accepts(word) is expected


@pytest.mark.parametrize(
    "word, expected",
    [("aba", True), ("aaaba", True), ("abaaa", True), ("abaa", False),
     ("ba", False), ("", False), ("ab", False)],
)
def test_15_twin(word, expected):
    assert twin().accepts(word) is expected


def test_15_initial_state_final_accepts_empty_word():
    assert single_final().accepts("")
    assert not single_final().accepts("a")


def test_15_no_final_state_accepts_nothing():
    assert not any(single().accepts(w) for w in all_words(4))


def test_15_partial_dfa_blocks():
    assert not messy().accepts("ba")
    assert messy().accepts("a")


def test_15_symbol_outside_alphabet_is_rejected():
    assert not line().accepts("z")
    assert not line().accepts("abz")


def test_15_nfa_epsilon_cycle():
    assert eps().accepts("a")
    assert not eps().accepts("")
    assert not eps().accepts("aa")


def test_15_nfa_nondeterminism():
    assert nondet().accepts("a")
    assert nondet().accepts("aaaa")
    assert not nondet().accepts("")


def test_15_diamond():
    assert diamond().accepts("aa") and diamond().accepts("ba")
    assert not diamond().accepts("ab")


@pytest.mark.parametrize(
    "word, expected",
    [("a", True), ("ab", True), ("abbb", True), ("", False), ("b", False),
     ("ba", False), ("aa", False)],
)
def test_15_gnfa_with_loop(word, expected):
    assert gn().accepts(word) is expected


@pytest.mark.parametrize(
    "regex, word, expected",
    [("ab|b", "ab", True), ("ab|b", "b", True), ("ab|b", "a", False),
     ("a*", "", True), ("a*", "aaa", True), ("a*", "b", False),
     ("(ab)*", "abab", True), ("(ab)*", "aba", False), ("", "", True),
     ("", "a", False)],
)
def test_15_gnfa_regex_labels(regex, word, expected):
    assert gnfa({("i", "f"): regex}).accepts(word) is expected


def test_15_matches_reference_on_random_automata():
    for machine in random_automata():
        for word in all_words(5):
            assert machine.accepts(word) == reference_accepts(machine, word)


def test_15_matches_library_accepts_input():
    for machine in random_automata(80):
        for word in all_words(4):
            assert machine.accepts(word) == machine.accepts_input(word)


def test_15_long_word():
    assert loop().accepts("a" * 2000)
    assert not loop().accepts("a" * 2000 + "b")


def test_15_returns_bool():
    assert isinstance(line().accepts("ab"), bool)


def test_15_does_not_modify_automaton():
    machine = eps()
    before = snapshot(machine)
    machine.accepts("a")
    assert snapshot(machine) == before


# ---------------------------------------------------------------------------
# 16. Trace d'exécution
# ---------------------------------------------------------------------------

def test_16_accepted_word():
    assert line().trace("ab") == (
        frozenset({"0"}), frozenset({"1"}), frozenset({"2"})
    )


def test_16_blocked_word():
    assert line().trace("ba") == (
        frozenset({"0"}), frozenset(), frozenset()
    )


def test_16_empty_word():
    assert line().trace("") == (frozenset({"0"}),)


def test_16_cycle():
    assert even().trace("aaa") == tuple(
        frozenset({s}) for s in ("0", "1", "0", "1")
    )


def test_16_nondeterministic_sets():
    assert nondet().trace("aa") == (
        frozenset({"0"}), frozenset({"0", "1"}), frozenset({"0", "1"})
    )


def test_16_epsilon_closure_before_first_letter():
    assert eps().trace("a") == (
        frozenset({"0", "1"}), frozenset({"2"})
    )


def test_16_epsilon_closure_after_letter():
    machine = nfa(
        {"0": {"a": {"1"}}, "1": {"": {"2"}}}, {"0", "1", "2"}, {"2"}
    )
    assert machine.trace("a")[1] == frozenset({"1", "2"})


def test_16_gnfa_shows_real_states_only():
    assert gn().trace("ab") == (
        frozenset({"i"}), frozenset({"m", "f"}), frozenset({"m", "f"})
    )


def test_16_gnfa_dead_branch():
    assert gn().trace("bb") == (
        frozenset({"i"}), frozenset({"d"}), frozenset()
    )


def test_16_unknown_symbol_raises():
    with pytest.raises(ValueError):
        line().trace("z")


def test_16_unknown_symbol_in_the_middle_raises():
    with pytest.raises(ValueError):
        line().trace("abz")


def test_16_length_is_word_length_plus_one():
    for machine in random_automata(60):
        for word in ("", "a", "ab", "abba"):
            assert len(machine.trace(word)) == len(word) + 1


def test_16_last_step_decides_acceptance():
    for machine in random_automata():
        for word in all_words(4):
            last = machine.trace(word)[-1]
            assert bool(last & set(machine.final_states)) == (
                machine.accepts(word)
            )


def test_16_blocked_stays_blocked():
    for machine in random_automata(60):
        steps = machine.trace("abab")
        for before, after in zip(steps, steps[1:]):
            if not before:
                assert not after


def test_16_steps_are_frozensets_of_states():
    for machine in random_automata(40):
        for step in machine.trace("aab"):
            assert isinstance(step, frozenset)
            assert step <= frozenset(machine.states)


def test_16_returns_tuple():
    assert isinstance(line().trace("ab"), tuple)


def test_16_does_not_modify_automaton():
    machine = nondet()
    before = snapshot(machine)
    machine.trace("aaa")
    assert snapshot(machine) == before


# ---------------------------------------------------------------------------
# 17. États atteignables depuis un état
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "make, state, expected",
    [(line, "0", {"0", "1", "2"}), (line, "1", {"1", "2"}),
     (line, "2", {"2"}), (messy, "x", {"x", "1"}), (messy, "p", {"p"}),
     (messy, "0", {"0", "1", "p"}), (loop, "0", {"0"}),
     (twin, "2", {"2", "3"}), (twin, "1", {"0", "1", "2", "3"}),
     (diamond, "1", {"1", "3"}), (eps, "0", {"0", "1", "2"}),
     (eps, "3", {"3"}), (nondet, "0", {"0", "1"}), (nondet, "1", {"1"}),
     (gn, "m", {"m", "f"}), (gn, "d", {"d"}), (gn, "i", {"i", "m", "d", "f"})],
)
def test_17_known_cases(make, state, expected):
    assert make().reachable_states(state) == expected


def test_17_includes_start_state():
    for machine in random_automata(60):
        for q in machine.states:
            assert q in machine.reachable_states(q)


def test_17_from_initial_state_equals_accessible_states():
    for machine in random_automata():
        assert machine.reachable_states(machine.initial_state) == (
            machine.accessible_states()
        )


def test_17_matches_transitive_closure():
    for machine in random_automata():
        reach = closure_reference(machine)
        for start in machine.states:
            expected = {q for q in machine.states if reach[(start, q)]}
            assert machine.reachable_states(start) == expected


def test_17_is_transitive():
    for machine in random_automata(60):
        for p in machine.states:
            for q in machine.reachable_states(p):
                assert machine.reachable_states(q) <= (
                    machine.reachable_states(p)
                )


def test_17_unknown_state_raises():
    with pytest.raises(ValueError):
        line().reachable_states("zz")


def test_17_returns_frozenset():
    assert isinstance(line().reachable_states("0"), frozenset)


def test_17_long_chain():
    assert len(chain(5000).reachable_states("0")) == 5000


def test_17_does_not_modify_automaton():
    machine = messy()
    before = snapshot(machine)
    machine.reachable_states("0")
    assert snapshot(machine) == before


# ---------------------------------------------------------------------------
# 18. Prédécesseurs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "make, state, expected",
    [(line, "0", set()), (line, "1", {"0"}), (line, "2", {"1"}),
     (messy, "1", {"0", "x"}), (messy, "p", {"0", "p"}), (messy, "x", set()),
     (loop, "0", {"0"}), (diamond, "3", {"1", "2"}), (diamond, "0", set()),
     (eps, "0", {"1"}), (eps, "2", {"1"}), (eps, "3", set()),
     (nondet, "0", {"0"}), (nondet, "1", {"0"}), (gn, "f", {"m"}),
     (gn, "m", {"i", "m"}), (gn, "i", set())],
)
def test_18_direct_predecessors(make, state, expected):
    assert make().predecessors(state) == expected


@pytest.mark.parametrize(
    "make, state, expected",
    [(line, "2", {"0", "1"}), (line, "0", set()), (messy, "1", {"0", "x"}),
     (twin, "3", {"0", "1", "2", "3"}), (loop, "0", {"0"}),
     (diamond, "3", {"0", "1", "2"}), (eps, "2", {"0", "1"}),
     (gn, "f", {"i", "m"})],
)
def test_18_ancestors(make, state, expected):
    assert make().ancestors(state) == expected


def test_18_predecessors_match_edge_scan():
    for machine in random_automata():
        for q in machine.states:
            expected = {p for p, _, t in machine._edges() if t == q}
            assert machine.predecessors(q) == expected


def test_18_predecessors_are_subset_of_ancestors():
    for machine in random_automata(80):
        for q in machine.states:
            assert machine.predecessors(q) <= machine.ancestors(q)


def test_18_ancestors_match_transitive_closure():
    for machine in random_automata():
        reach = closure_reference(machine)
        for q in machine.states:
            expected = {
                p for p in machine.states
                if has_nontrivial_path(machine, reach, p, q)
            }
            assert machine.ancestors(q) == expected


def test_18_ancestors_duality_with_reachable_states():
    for machine in random_automata(60):
        for p in machine.states:
            for q in machine.reachable_states(p) - {p}:
                assert p in machine.ancestors(q)


def test_18_unknown_state_raises():
    with pytest.raises(ValueError):
        line().predecessors("zz")
    with pytest.raises(ValueError):
        line().ancestors("zz")


def test_18_returns_frozensets():
    assert isinstance(line().predecessors("1"), frozenset)
    assert isinstance(line().ancestors("1"), frozenset)


def test_18_long_chain_ancestors():
    assert len(chain(5000).ancestors("4999")) == 4999


def test_18_does_not_modify_automaton():
    machine = messy()
    before = snapshot(machine)
    machine.predecessors("1")
    machine.ancestors("1")
    assert snapshot(machine) == before


# ---------------------------------------------------------------------------
# 19. Sous-automate induit
# ---------------------------------------------------------------------------

def test_19_all_states_gives_same_language():
    sub = line().subautomaton({"0", "1", "2"})
    assert sub.accepts("ab") and not sub.accepts("a")


def test_19_restriction_removes_states():
    assert line().subautomaton({"0", "1"}).states == {"0", "1"}


def test_19_final_state_removed_gives_empty_language():
    assert line().subautomaton({"0", "1"}).is_empty()


def test_19_only_edges_inside_are_kept():
    sub = line().subautomaton({"0", "1"})
    assert sub._edges() == [("0", "a", "1")]


def test_19_initial_state_alone():
    sub = loop().subautomaton({"0"})
    assert sub.states == {"0"} and sub.accepts("aaa")


def test_19_missing_initial_state_raises():
    with pytest.raises(ValueError):
        line().subautomaton({"1", "2"})


def test_19_empty_set_raises():
    with pytest.raises(ValueError):
        line().subautomaton(set())


def test_19_unknown_state_raises():
    with pytest.raises(ValueError):
        line().subautomaton({"0", "zz"})


def test_19_accepts_any_iterable():
    assert line().subautomaton(["0", "1"]).states == {"0", "1"}
    assert line().subautomaton(s for s in ("0", "1")).states == {"0", "1"}
    assert line().subautomaton(("0",)).states == {"0"}


def test_19_same_class():
    assert isinstance(line().subautomaton({"0"}), ExtendedDFA)
    assert isinstance(eps().subautomaton({"0"}), ExtendedNFA)
    assert isinstance(gn().subautomaton({"i", "f"}), ExtendedGNFA)


def test_19_returns_new_object():
    machine = line()
    assert machine.subautomaton(machine.states) is not machine


def test_19_original_is_unchanged():
    machine = messy()
    before = snapshot(machine)
    machine.subautomaton({"0", "1"})
    assert snapshot(machine) == before


def test_19_final_states_are_restricted():
    assert messy().subautomaton({"0", "p"}).final_states == set()


def test_19_nfa_epsilon_edges_inside_are_kept():
    sub = eps().subautomaton({"0", "1", "2"})
    assert sub.accepts("a") and not sub.accepts("")


def test_19_gnfa_needs_initial_and_final_states():
    with pytest.raises(ValueError):
        gn().subautomaton({"i", "m"})
    with pytest.raises(ValueError):
        gn().subautomaton({"f", "m"})


def test_19_gnfa_restriction():
    sub = gn().subautomaton({"i", "m", "f"})
    assert sub.states == {"i", "m", "f"}
    assert sub.accepts("abb")


def test_19_all_states_preserves_language_on_random_automata():
    for machine in random_automata(80):
        sub = machine.subautomaton(machine.states)
        for word in all_words(4):
            assert sub.accepts(word) == machine.accepts(word)


def test_19_edges_are_a_subset_of_original_edges():
    for machine in random_automata(80):
        keep = set(machine.states)
        if len(keep) > 1:
            keep.discard(sorted(keep - {machine.initial_state})[0])
        original = set(machine._edges())
        assert set(machine.subautomaton(keep)._edges()) <= original


def test_19_useful_states_give_the_trim_automaton():
    for machine in random_automata(80):
        useful = machine.useful_states()
        if useful:
            assert machine.subautomaton(useful).states == (
                machine.trim().states
            )


# ---------------------------------------------------------------------------
# 20. Test de complétude
# ---------------------------------------------------------------------------

def complete_dfa():
    """DFA complet à deux états."""
    return dfa(
        {"0": {"a": "1", "b": "0"}, "1": {"a": "1", "b": "0"}}, {"1"}
    )


@pytest.mark.parametrize(
    "make, expected",
    [(complete_dfa, True), (line, False), (loop, False), (single, False),
     (messy, False), (even, False), (twin, False), (diamond, False),
     (eps, False), (nondet, False)],
)
def test_20_known_automata(make, expected):
    assert make().is_complete() is expected


def test_20_single_symbol_alphabet_loop_is_complete():
    assert dfa({"0": {"a": "0"}}, {"0"}, symbols="a").is_complete()


def test_20_complete_with_explicit_sink():
    machine = dfa(
        {"0": {"a": "1", "b": "s"}, "1": {"a": "s", "b": "s"},
         "s": {"a": "s", "b": "s"}},
        {"1"},
    )
    assert machine.is_complete()


def test_20_one_missing_transition_is_enough():
    machine = dfa(
        {"0": {"a": "0", "b": "0"}, "1": {"a": "1"}}, {"1"}
    )
    assert not machine.is_complete()


def test_20_nfa_complete():
    machine = nfa(
        {"0": {"a": {"0", "1"}, "b": {"0"}}, "1": {"a": {"1"}, "b": {"0"}}},
        {"0", "1"}, {"1"},
    )
    assert machine.is_complete()


def test_20_nfa_epsilon_transitions_do_not_count():
    machine = nfa(
        {"0": {"": {"0"}, "a": {"0"}}}, {"0"}, {"0"}
    )
    assert not machine.is_complete()


def test_20_nfa_missing_symbol_on_one_state():
    machine = nfa(
        {"0": {"a": {"0"}, "b": {"0"}}, "1": {"a": {"0"}}},
        {"0", "1"}, {"1"},
    )
    assert not machine.is_complete()


def test_20_gnfa_is_refused():
    with pytest.raises(NotImplementedError):
        gn().is_complete()


def test_20_matches_definition_on_random_automata():
    for machine in random_automata():
        expected = all(
            any(p == q and a == s for p, a, _ in machine._edges())
            for q in machine.states
            for s in machine.input_symbols
        )
        assert machine.is_complete() == expected


def test_20_partial_dfa_after_removing_one_edge():
    table = {"0": {"a": "0", "b": "0"}}
    assert dfa(table, {"0"}).is_complete()
    del table["0"]["b"]
    assert not dfa(table, {"0"}).is_complete()


def test_20_trim_of_complete_automaton_may_become_incomplete():
    machine = dfa(
        {"0": {"a": "1", "b": "s"}, "1": {"a": "1", "b": "s"},
         "s": {"a": "s", "b": "s"}},
        {"1"},
    )
    assert machine.is_complete()
    assert not machine.trim().is_complete()


def test_20_long_chain_is_incomplete():
    assert not chain(5000).is_complete()


def test_20_returns_bool():
    assert isinstance(line().is_complete(), bool)


def test_20_does_not_modify_automaton():
    machine = messy()
    before = snapshot(machine)
    machine.is_complete()
    assert snapshot(machine) == before

