import pytest

from automata_extensions.fa import ExtendedDFA, ExtendedNFA


@pytest.fixture
def chain_dfa():
    return ExtendedDFA(
        states={'q0', 'q1', 'q2'},
        input_symbols={'a', 'b'},
        transitions={
            'q0': {'a': 'q1'},
            'q1': {'b': 'q2'},
            'q2': {'a': 'q2'},
        },
        initial_state='q0',
        final_states={'q2'},
        allow_partial=True,
    )


@pytest.fixture
def even_a_dfa():
    return ExtendedDFA(
        states={'e', 'o'},
        input_symbols={'a', 'b'},
        transitions={
            'e': {'a': 'o', 'b': 'e'},
            'o': {'a': 'e', 'b': 'o'},
        },
        initial_state='e',
        final_states={'e'},
    )


@pytest.fixture
def messy_dfa():
    return ExtendedDFA(
        states={'1', '2', '3', '4', '5'},
        input_symbols={'a', 'b'},
        transitions={
            '1': {'a': '2', 'b': '3'},
            '2': {'a': '2', 'b': '3'},
            '3': {'a': '3', 'b': '3'},
            '4': {'a': '2', 'b': '5'},
            '5': {'a': '5', 'b': '5'},
        },
        initial_state='1',
        final_states={'2'},
    )


@pytest.fixture
def ends_ab_nfa():
    return ExtendedNFA(
        states={'p', 'q', 'r'},
        input_symbols={'a', 'b'},
        transitions={
            'p': {'a': {'p', 'q'}, 'b': {'p'}},
            'q': {'b': {'r'}},
            'r': {},
        },
        initial_state='p',
        final_states={'r'},
    )


@pytest.fixture
def eps_nfa():
    return ExtendedNFA(
        states={'s', 't', 'u'},
        input_symbols={'a', 'b'},
        transitions={
            's': {'': {'t'}},
            't': {'a': {'u'}},
            'u': {'b': {'t'}},
        },
        initial_state='s',
        final_states={'u'},
    )
