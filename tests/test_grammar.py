import pytest

from automata_extensions import ContextFreeGrammar, RegularGrammar
from automata_extensions.fa import ExtendedDFA


def test_automaton_to_right_grammar(ends_ab_nfa):
    grammar = ends_ab_nfa.to_right_grammar()
    assert grammar.is_right_linear()
    assert grammar.generates('aab')
    assert not grammar.generates('aba')
    assert grammar.to_nfa().language_equals(ends_ab_nfa)


def test_automaton_to_left_grammar(chain_dfa):
    grammar = chain_dfa.to_left_grammar()
    assert grammar.is_left_linear()
    assert not grammar.is_right_linear()
    assert grammar.generates('abaa')
    assert not grammar.generates('ba')
    assert grammar.to_nfa().language_equals(chain_dfa)


def test_grammar_roundtrip_with_epsilon(eps_nfa):
    grammar = eps_nfa.to_grammar()
    assert grammar.to_nfa().language_equals(eps_nfa)
    assert grammar.to_dfa().language_equals(eps_nfa)


def test_regular_grammar_with_words_in_rules():
    grammar = RegularGrammar.from_text('S -> abS | c')
    assert grammar.is_right_linear()
    nfa = grammar.to_nfa()
    assert nfa.accepts('ababc')
    assert not nfa.accepts('aba')


def test_neither_linear_is_rejected():
    with pytest.raises(ValueError):
        RegularGrammar.from_text('S -> aSb | ε')


def test_validation_errors():
    with pytest.raises(ValueError):
        ContextFreeGrammar({'S'}, {'S'}, [], 'S')
    with pytest.raises(ValueError):
        ContextFreeGrammar({'S'}, {'a'}, [('S', ('x',))], 'S')
    with pytest.raises(ValueError):
        ContextFreeGrammar({'S'}, {'a'}, [], 'T')


def test_immutability():
    grammar = ContextFreeGrammar.from_text('S -> aSb | ε')
    with pytest.raises(AttributeError):
        grammar.start = 'T'


def test_leftmost_and_rightmost_derivations():
    grammar = ContextFreeGrammar.from_text('S -> aSb | ε')
    left = grammar.leftmost_derivation('aabb')
    assert left[0] == ('S',)
    assert left[-1] == ('a', 'a', 'b', 'b')
    assert len(left) == 4
    right = grammar.rightmost_derivation('aabb')
    assert right[-1] == ('a', 'a', 'b', 'b')
    assert grammar.derive('') == [('S',), ()]
    assert grammar.leftmost_derivation('aab') is None
    assert not grammar.generates('ba')


def test_expression_grammar_parse_tree():
    grammar = ContextFreeGrammar.from_text('E -> E+T | T\nT -> T*F | F\nF -> (E) | a')
    tree = grammar.parse('a+a*a')
    assert tree is not None
    assert tree.word() == 'a+a*a'
    assert tree.depth() >= 4
    assert ('E', ('E', '+', 'T')) in tree.productions()
    assert grammar.parse('a+') is None


def test_parse_tree_with_epsilon_and_dot():
    grammar = ContextFreeGrammar.from_text('S -> aSb | ε')
    tree = grammar.parse('ab')
    assert tree.word() == 'ab'
    assert str(tree) == 'S(a S(ε) b)'
    assert tree.to_dot().startswith('digraph')


def test_ambiguity_free_nullable_cycle():
    grammar = ContextFreeGrammar.from_text('S -> SS | a | ε')
    assert grammar.generates('aa')
    assert grammar.generates('')
    assert grammar.nullable_variables() == {'S'}


def test_min_yield():
    grammar = ContextFreeGrammar.from_text('S -> aS | b\nA -> A')
    yields = grammar.min_yield()
    assert yields['S'] == 1
    assert yields['A'] == float('inf')


def test_text_rendering():
    grammar = ContextFreeGrammar.from_text('S -> aS | b')
    assert grammar.to_text() == 'S -> a S | b'
    assert str(grammar) == grammar.to_text()


def test_grammar_to_dfa_language():
    grammar = RegularGrammar.from_text('S -> aS | bT\nT -> bT | ε')
    dfa = grammar.to_dfa()
    assert dfa.language_equals(ExtendedDFA.from_derivatives('a*bb*'))
