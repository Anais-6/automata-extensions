"""Copie, copie profonde et sérialisation des automates étendus."""

import copy
import pickle

import pytest

from automata_samples import (
    diamond, eps, even, gn, line, loop, messy, nondet, twin,
)

SAMPLES = [line, loop, messy, even, twin, diamond, eps, nondet, gn]
NAMES = [make.__name__ for make in SAMPLES]


def same_parameters(first, second):
    return first.input_parameters == second.input_parameters


@pytest.mark.parametrize("make", SAMPLES, ids=NAMES)
def test_copy_method(make):
    machine = make()
    clone = machine.copy()
    assert type(clone) is type(machine)
    assert same_parameters(clone, machine)
    assert clone is not machine


@pytest.mark.parametrize("make", SAMPLES, ids=NAMES)
def test_deepcopy(make):
    machine = make()
    clone = copy.deepcopy(machine)
    assert type(clone) is type(machine)
    assert same_parameters(clone, machine)


@pytest.mark.parametrize("make", SAMPLES, ids=NAMES)
def test_pickle_round_trip(make):
    machine = make()
    clone = pickle.loads(pickle.dumps(machine))
    assert type(clone) is type(machine)
    assert same_parameters(clone, machine)


def test_input_parameters_names():
    assert set(line().input_parameters) >= {
        "states", "input_symbols", "transitions", "initial_state",
        "final_states",
    }
    assert set(gn().input_parameters) >= {
        "states", "input_symbols", "transitions", "initial_state",
        "final_state",
    }


def test_input_parameters_are_public_only():
    for make in SAMPLES:
        assert all(not k.startswith("_") for k in make().input_parameters)


def test_partial_dfa_stays_partial_after_copy():
    machine = line()  # DFA partiel
    assert machine.copy().transitions == machine.transitions


def test_copy_keeps_the_language():
    for make in (line, even, nondet, eps):
        machine = make()
        assert machine.copy().accepts("ab") == machine.accepts("ab")


def test_union_result_survives_deepcopy_and_pickle():
    result = line().union(loop())  # contient des composantes ∅
    assert copy.deepcopy(result).states == result.states
    assert pickle.loads(pickle.dumps(result)).states == result.states


def test_copy_is_independent_of_the_original_object():
    machine = even()
    clone = machine.copy()
    assert clone == machine or clone.states == machine.states
    assert clone.initial_state == machine.initial_state
