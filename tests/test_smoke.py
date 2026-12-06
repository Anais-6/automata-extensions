"""Tests de fumée du bloc 0."""

from automata_extensions.fa import (
    ExtendedDFA,
    ExtendedFA,
    ExtendedGNFA,
    ExtendedNFA,
)


def test_dfa_creation() -> None:
    dfa = ExtendedDFA(
        states={"q0", "q1"},
        input_symbols={"a"},
        transitions={"q0": {"a": "q1"}, "q1": {"a": "q1"}},
        initial_state="q0",
        final_states={"q1"},
    )
    assert isinstance(dfa, ExtendedFA)
    assert dfa.accepts_input("a")
    assert not dfa.accepts_input("")


def test_nfa_creation() -> None:
    nfa = ExtendedNFA(
        states={"q0", "q1"},
        input_symbols={"a"},
        transitions={"q0": {"": {"q1"}}, "q1": {"a": {"q1"}}},
        initial_state="q0",
        final_states={"q1"},
    )
    assert isinstance(nfa, ExtendedFA)
    assert nfa.accepts_input("")
    assert nfa.accepts_input("aa")


def test_gnfa_creation() -> None:
    gnfa = ExtendedGNFA(
        states={"qi", "q0", "qf"},
        input_symbols={"a"},
        transitions={
            "qi": {"q0": "", "qf": None},
            "q0": {"q0": "a", "qf": ""},
        },
        initial_state="qi",
        final_state="qf",
    )
    assert isinstance(gnfa, ExtendedFA)
