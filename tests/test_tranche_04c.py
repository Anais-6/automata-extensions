"""Tranche 4c : algorithme n°39 (élimination d'états), au moins 15 tests."""

import random

import pytest

from automata_samples import (
    chain, diamond, dfa, eps, even, gn, gnfa, line, loop, messy, nfa,
    nondet, random_automata, ref_lang, single, single_final, twin,
)
from automata_extensions.fa import ExtendedGNFA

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


def normalized_line():
    """GNFA i -a-> m -b-> f et i -b-> d (état mort)."""
    return gnfa({("i", "m"): "a", ("m", "f"): "b", ("i", "d"): "b"},
                inner=("m", "d"))


def label(machine, source, target):
    return machine.transitions[source][target]


def inner(machine):
    return set(machine.states) - {machine.initial_state,
                                  machine.final_state}


# ---------------------------------------------------------------------------
# eliminate_state
# ---------------------------------------------------------------------------

def test_39_returns_gnfa():
    for make in SAMPLES:
        assert isinstance(make().eliminate_state("0" if make not in
                                                 (gn,) else "m"),
                          ExtendedGNFA)


def test_39_gnfa_concatenation():
    result = normalized_line().eliminate_state("m")
    assert label(result, "i", "f") == "ab"


def test_39_gnfa_removes_exactly_one_state():
    machine = normalized_line()
    result = machine.eliminate_state("d")
    assert result.states == machine.states - {"d"}


def test_39_gnfa_keeps_initial_and_final():
    result = normalized_line().eliminate_state("m")
    assert result.initial_state == "i" and result.final_state == "f"


def test_39_dead_state_elimination_leaves_language():
    machine = normalized_line()
    result = machine.eliminate_state("d")
    assert ref_lang(result) == ref_lang(machine) == frozenset({"ab"})


def test_39_self_loop_gives_star():
    machine = gnfa({("i", "m"): "a", ("m", "m"): "b", ("m", "f"): ""},
                   inner=("m",))
    assert label(machine.eliminate_state("m"), "i", "f") == "ab*"


def test_39_loop_on_union_is_parenthesized():
    machine = gnfa({("i", "m"): "a", ("m", "m"): "a|b", ("m", "f"): "b"},
                   inner=("m",))
    result = machine.eliminate_state("m")
    assert label(result, "i", "f") == "a(a|b)*b"


def test_39_parallel_paths_become_union():
    machine = gnfa({("i", "m"): "a", ("m", "f"): "b", ("i", "f"): "b"},
                   inner=("m",))
    result = machine.eliminate_state("m")
    assert label(result, "i", "f") == "b|ab"


def test_39_epsilon_union_uses_option():
    machine = gnfa({("i", "m"): "a", ("m", "f"): "", ("i", "f"): ""},
                   inner=("m",))
    result = machine.eliminate_state("m")
    assert label(result, "i", "f") == "a?"


def test_39_no_path_gives_none():
    machine = gnfa({("i", "m"): "a", ("i", "f"): "b"}, inner=("m",))
    result = machine.eliminate_state("m")
    assert label(result, "i", "f") == "b"


def test_39_empty_language_gives_none_label():
    machine = gnfa({("i", "m"): "a"}, inner=("m",))
    result = machine.eliminate_state("m")
    assert label(result, "i", "f") is None
    assert result.is_empty()


def test_39_several_inner_states_keep_cross_edges():
    machine = gnfa(
        {("i", "x"): "a", ("i", "y"): "b", ("x", "y"): "a", ("y", "f"): "b"},
        inner=("x", "y"),
    )
    result = machine.eliminate_state("x")
    assert label(result, "i", "y") == "b|aa"
    assert ref_lang(result) == ref_lang(machine)


def test_39_dfa_is_normalized_first():
    result = line().eliminate_state("1")
    assert result.states == {"0", "2", "start", "accept"}
    assert label(result, "0", "2") == "ab"
    assert label(result, "start", "0") == ""
    assert label(result, "2", "accept") == ""


def test_39_original_initial_state_is_eliminable_for_a_dfa():
    result = line().eliminate_state("0")
    assert label(result, "start", "1") == "a"


def test_39_original_final_state_is_eliminable_for_a_dfa():
    result = line().eliminate_state("2")
    assert label(result, "1", "accept") == "b"


def test_39_nfa_with_epsilon_edges():
    result = eps().eliminate_state("0")
    assert label(result, "start", "1") == ""
    assert ref_lang(result) == ref_lang(eps())


def test_39_fresh_names_avoid_collision():
    machine = dfa({"start": {"a": "accept"}, "accept": {}}, {"accept"},
                  initial="start")
    result = machine.eliminate_state("start")
    assert len(result.states) == 3
    assert result.initial_state not in {"start", "accept"}
    assert result.final_state not in {"start", "accept"}
    assert ref_lang(result) == frozenset({"a"})


def test_39_unknown_state_raises():
    with pytest.raises(ValueError):
        normalized_line().eliminate_state("zzz")


def test_39_initial_state_of_gnfa_raises():
    with pytest.raises(ValueError):
        normalized_line().eliminate_state("i")


def test_39_final_state_of_gnfa_raises():
    with pytest.raises(ValueError):
        normalized_line().eliminate_state("f")


def test_39_normalized_boundary_of_dfa_raises():
    with pytest.raises(ValueError):
        line().eliminate_state("start")
    with pytest.raises(ValueError):
        line().eliminate_state("accept")


def test_39_reserved_symbol_alphabet_rejected():
    machine = dfa({"0": {"*": "0"}}, {"0"}, symbols="*")
    with pytest.raises(ValueError):
        machine.eliminate_state("0")


def test_39_does_not_modify_original():
    for make in SAMPLES:
        machine = make()
        before = snapshot(machine)
        state = sorted(inner(machine))[0] if make is gn else "0"
        machine.eliminate_state(state)
        assert snapshot(machine) == before


def test_39_keeps_alphabet():
    assert line().eliminate_state("1").input_symbols == {"a", "b"}


@pytest.mark.parametrize("make", [line, loop, even, twin, diamond, messy,
                                  eps, nondet])
def test_39_language_preserved_for_every_state(make):
    machine = make()
    expected = ref_lang(machine, 6)
    for state in sorted(machine.states):
        assert ref_lang(machine.eliminate_state(state), 6) == expected


def test_39_language_preserved_gnfa_inner_states():
    machine = gn()
    for state in ("m", "d"):
        assert ref_lang(machine.eliminate_state(state), 6) == \
            ref_lang(machine, 6)


def test_39_random_single_elimination_preserves_language():
    for machine in random_automata(40):
        expected = ref_lang(machine, 4)
        for state in sorted(machine.states)[:2]:
            assert ref_lang(machine.eliminate_state(state), 4) == expected


# ---------------------------------------------------------------------------
# eliminate_states
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "make, expected",
    [(line, "ab"), (loop, "a*"), (even, "(aa)*"),
     (twin, "a(aa)*ba(aa)*"), (diamond, "aa|ba"), (nondet, "a*a"),
     (messy, "a"), (eps, "a"), (single_final, "")],
)
def test_39_full_elimination_labels(make, expected):
    result = make().eliminate_states()
    assert label(result, result.initial_state, result.final_state) == \
        expected


def test_39_full_elimination_empty_language():
    result = single().eliminate_states()
    assert label(result, result.initial_state, result.final_state) is None


def test_39_full_elimination_gnfa():
    result = gn().eliminate_states()
    assert result.states == {"i", "f"}
    assert label(result, "i", "f") == "ab*"


def test_39_full_elimination_leaves_two_states():
    for make in SAMPLES:
        assert len(make().eliminate_states().states) == 2


@pytest.mark.parametrize("make", SAMPLES)
def test_39_full_elimination_preserves_language(make):
    machine = make()
    assert ref_lang(machine.eliminate_states(), 6) == ref_lang(machine, 6)


def test_39_explicit_order_partial():
    machine = twin()
    result = machine.eliminate_states(["1", "2"])
    assert result.states == {"0", "3", "start", "accept"}
    assert ref_lang(result, 7) == ref_lang(machine, 7)


def test_39_every_order_gives_same_language():
    machine = diamond()
    states = ["0", "1", "2", "3"]
    expected = ref_lang(machine, 5)
    rng = random.Random(4)
    for _ in range(12):
        rng.shuffle(states)
        assert ref_lang(machine.eliminate_states(list(states)), 5) == expected


def test_39_empty_order_only_normalizes():
    machine = line()
    result = machine.eliminate_states([])
    assert len(result.states) == len(machine.states) + 2


def test_39_order_with_unknown_state_raises():
    with pytest.raises(ValueError):
        line().eliminate_states(["zzz"])


def test_39_order_with_repeated_state_raises():
    with pytest.raises(ValueError):
        line().eliminate_states(["1", "1"])


def test_39_order_with_boundary_state_raises():
    with pytest.raises(ValueError):
        normalized_line().eliminate_states(["i"])


def test_39_default_order_is_deterministic():
    first = twin().eliminate_states()
    second = twin().eliminate_states()
    assert first.transitions == second.transitions


def test_39_eliminate_states_does_not_modify():
    for make in SAMPLES:
        machine = make()
        before = snapshot(machine)
        machine.eliminate_states()
        assert snapshot(machine) == before


def test_39_random_full_elimination_preserves_language():
    for machine in random_automata(60):
        assert ref_lang(machine.eliminate_states(), 4) == ref_lang(machine, 4)


def test_39_random_full_elimination_two_states():
    for machine in random_automata(80):
        assert len(machine.eliminate_states().states) == 2


def test_39_random_orders_preserve_language():
    rng = random.Random(9)
    for machine in random_automata(30):
        order = sorted(machine.states)
        rng.shuffle(order)
        assert ref_lang(machine.eliminate_states(order), 4) == \
            ref_lang(machine, 4)


def test_39_long_chain():
    result = chain(25).eliminate_states()
    assert label(result, result.initial_state, result.final_state) == \
        "a" * 24


def test_39_labels_are_valid_regex_for_accepts():
    # Les étiquettes produites sont relues par GNFA.accepts.
    result = nondet().eliminate_states()
    assert result.accepts("a") and result.accepts("aaa")
    assert not result.accepts("") and not result.accepts("b")


def test_39_idempotent_on_two_state_gnfa():
    once = twin().eliminate_states()
    twice = once.eliminate_states()
    assert twice.transitions == once.transitions


def test_39_star_of_star_is_simplified():
    machine = gnfa(
        {("i", "x"): "b", ("x", "y"): "", ("y", "y"): "a", ("y", "x"): "",
         ("x", "f"): "b"},
        inner=("x", "y"),
    )
    result = machine.eliminate_states(["y", "x"])
    assert label(result, "i", "f") == "ba*b"


def test_39_star_of_optional_is_simplified():
    machine = gnfa(
        {("i", "x"): "b", ("x", "x"): "a", ("x", "y"): "", ("y", "x"): "",
         ("x", "f"): "b"},
        inner=("x", "y"),
    )
    result = machine.eliminate_states(["y", "x"])
    assert label(result, "i", "f") == "ba*b"
    assert ref_lang(result) == ref_lang(machine)

