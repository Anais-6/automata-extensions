import pytest

from automata_extensions.fa import ExtendedDFA, ExtendedNFA
from automata_extensions.regex import EMPTY, EPSILON, Regex, parse


def test_parse_and_print():
    assert str(parse('a|b')) == 'a|b'
    assert str(parse('(ab)*')) == '(ab)*'
    assert str(parse('a**')) == 'a*'
    assert parse('') == EPSILON
    assert parse('()') == EPSILON
    assert parse('∅') == EMPTY


def test_parse_errors():
    for text in ['(a', 'a)', '*a', '|*']:
        with pytest.raises(ValueError):
            parse(text)


def test_nullable():
    assert parse('a*').nullable()
    assert not parse('ab*').nullable()
    assert parse('a?').nullable()
    assert not parse('a+').nullable()


def test_derivatives():
    expr = parse('(a|b)*abb')
    assert expr.derivative('c') == EMPTY
    assert expr.matches('aabb')
    assert not expr.matches('abab')
    assert parse('ab').derivative('a') == parse('b')
    assert parse('a*').derivative('a') == parse('a*')
    assert parse('ab').derivative_word('ab') == EPSILON


def test_simplify():
    assert str(parse('a|a')) == 'a'
    assert str(parse('a|∅')) == 'a'
    assert parse('a∅') == EMPTY
    assert parse('εa') == parse('a')
    assert str(parse('(a|ε)*')) == 'a*'


def test_thompson():
    nfa = parse('(a|b)*abb').to_nfa()
    assert nfa.accepts('abb')
    assert nfa.accepts('babb')
    assert not nfa.accepts('ab')
    assert ExtendedNFA.from_thompson('a+').accepts('aaa')
    assert not ExtendedNFA.from_thompson('a+').accepts('')


def test_derivative_dfa_is_complete_and_correct():
    dfa = ExtendedDFA.from_derivatives('(a|b)*abb')
    assert dfa.is_complete()
    assert dfa.accepts('aabb')
    assert not dfa.accepts('aba')
    assert dfa.language_equals(parse('(a|b)*abb').to_nfa())
    assert len(dfa.minimize().states) == 4


def test_regex_roundtrip_via_automata():
    for text in ['a*b', '(ab|ba)*', 'a(b|c)*d?', 'a|b|ab']:
        dfa = ExtendedDFA.from_derivatives(text)
        back = dfa.to_regex()
        assert back.to_dfa(dfa.input_symbols).language_equals(dfa)
        arden = dfa.to_regex('arden')
        assert arden.to_dfa(dfa.input_symbols).language_equals(dfa)


def test_empty_language_regex():
    dfa = ExtendedDFA.from_derivatives('∅', 'a')
    assert dfa.to_regex() == EMPTY
    assert dfa.to_regex('arden') == EMPTY


def test_to_regex_unknown_method(even_a_dfa):
    with pytest.raises(ValueError):
        even_a_dfa.to_regex('magic')


def test_regex_class_methods():
    expr = Regex.parse('ab*')
    assert expr.to_dfa().accepts('abbb')
    assert expr.symbols() == {'a', 'b'}
    assert (parse('a') | parse('b')).matches('b')
    assert (parse('a') + parse('b')).matches('ab')
