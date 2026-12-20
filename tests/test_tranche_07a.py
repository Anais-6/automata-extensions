"""Tranche 7a : conversions ``to_dfa``, ``to_nfa``, ``to_gnfa``."""

import pytest

from automata_extensions.fa import ExtendedDFA, ExtendedGNFA, ExtendedNFA

from automata_samples import (
    dfa,
    eps,
    even,
    gn,
    line,
    loop,
    messy,
    nondet,
    random_automata,
    ref_lang,
    twin,
)

MACHINES = [line, loop, messy, even, twin, eps, nondet, gn]
NAMES = [make.__name__ for make in MACHINES]


@pytest.mark.parametrize("make", MACHINES, ids=NAMES)
def test_every_conversion_keeps_the_language(make):
    machine = make()
    expected = ref_lang(machine, 5)
    assert ref_lang(machine.to_dfa(), 5) == expected
    assert ref_lang(machine.to_nfa(), 5) == expected
    assert ref_lang(machine.to_gnfa(), 5) == expected


def test_conversions_on_random_automata():
    for machine in random_automata(60):
        expected = ref_lang(machine, 5)
        assert ref_lang(machine.to_dfa(), 5) == expected
        assert ref_lang(machine.to_nfa(), 5) == expected
        assert ref_lang(machine.to_gnfa(), 5) == expected


@pytest.mark.parametrize("make", MACHINES, ids=NAMES)
def test_result_types(make):
    machine = make()
    assert isinstance(machine.to_dfa(), ExtendedDFA)
    assert isinstance(machine.to_nfa(), ExtendedNFA)
    assert isinstance(machine.to_gnfa(), ExtendedGNFA)


def test_dfa_is_copied_not_completed():
    machine = messy()
    copy = machine.to_dfa()
    assert copy is not machine
    assert copy.states == machine.states
    assert copy.transitions == machine.transitions
    assert not copy.is_complete()


def test_nfa_and_gnfa_give_complete_dfa():
    for machine in (nondet(), eps(), gn()):
        result = machine.to_dfa()
        assert result.is_complete()
        assert isinstance(result, ExtendedDFA)


def test_dfa_to_nfa_has_singleton_targets_and_same_states():
    machine = messy()
    result = machine.to_nfa()
    assert result.states == machine.states
    assert result.initial_state == machine.initial_state
    assert result.final_states == machine.final_states
    assert result.transitions["0"] == {"a": {"1"}, "b": {"p"}}
    assert result.transitions["1"] == {}
    assert result.transitions["x"] == {"a": {"1"}}


def test_nfa_copy_keeps_epsilon_transitions():
    machine = eps()
    result = machine.to_nfa()
    assert result.states == machine.states
    assert result.transitions["0"] == {"": {"1"}}
    assert result.transitions["1"] == {"": {"0"}, "a": {"2"}}
    assert result.transitions["3"] == {}


def test_gnfa_to_nfa_adds_states_and_keeps_original_ones():
    machine = gn()
    result = machine.to_nfa()
    assert machine.states < result.states
    assert result.initial_state == machine.initial_state
    assert result.final_states == {machine.final_state}
    assert result.input_symbols == machine.input_symbols


def test_to_gnfa_normal_form():
    result = line().to_gnfa()
    assert result.initial_state == "start"
    assert result.final_state == "accept"
    assert result.states == {"0", "1", "2", "start", "accept"}
    assert result.transitions["start"]["0"] == ""
    assert result.transitions["2"]["accept"] == ""
    assert result.transitions["0"]["1"] == "a"


def test_to_gnfa_of_gnfa_is_unchanged_language_and_states():
    machine = gn()
    result = machine.to_gnfa()
    assert result.states == machine.states
    assert result.initial_state == machine.initial_state
    assert result.final_state == machine.final_state


def test_to_gnfa_fresh_names_avoid_collisions():
    machine = dfa({"start": {"a": "accept"}, "accept": {}}, {"accept"},
                  initial="start")
    result = machine.to_gnfa()
    assert result.initial_state == "start'"
    assert result.final_state == "accept'"
    assert ref_lang(result, 3) == {"a"}


def test_to_gnfa_rejects_reserved_symbols():
    machine = dfa({"0": {"*": "0"}}, {"0"}, symbols="*")
    with pytest.raises(ValueError):
        machine.to_gnfa()


def test_conversions_do_not_modify_the_operand():
    machine = nondet()
    before = (set(machine.states), {q: {a: set(t) for a, t in r.items()}
                                    for q, r in machine.transitions.items()})
    machine.to_dfa()
    machine.to_nfa()
    machine.to_gnfa()
    assert before == (set(machine.states), {
        q: {a: set(t) for a, t in r.items()}
        for q, r in machine.transitions.items()})


def test_round_trip_dfa_nfa_dfa():
    for machine in random_automata(40):
        again = machine.to_nfa().to_dfa()
        assert again.language_equals(machine)
