"""Tranche 5d : dérivées de Brzozowski (n°49) et automate de Brzozowski (n°50).

Les références sont indépendantes du code testé : ``accepts_by_definition``
décide l'appartenance d'un mot en suivant la définition du langage d'une
expression (découpages du mot), sans aucune dérivée ; la minimisation de
Brzozowski est comparée à Hopcroft (``minimize``) par isomorphisme.
"""

import random

import pytest

from automata_extensions.fa import ExtendedDFA, ExtendedNFA
from automata_extensions.fa.mixins.operations import reverse_subsets
from automata_extensions.regex import (
    EMPTY,
    EPSILON,
    Concat,
    Empty,
    Epsilon,
    Star,
    Symbol,
    Union,
    parse,
)

from automata_samples import (
    all_words,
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
    reference_accepts,
    reference_isomorphic,
    single,
    single_final,
    twin,
)

# ----------------------------------------------------------------------
# Références
# ----------------------------------------------------------------------


def accepts_by_definition(expr, word):
    """Appartenance au langage selon la définition (découpages du mot)."""
    if isinstance(expr, Empty):
        return False
    if isinstance(expr, Epsilon):
        return word == ""
    if isinstance(expr, Symbol):
        return word == expr.value
    if isinstance(expr, Union):
        return any(accepts_by_definition(p, word) for p in expr.parts)
    if isinstance(expr, Concat):
        head = expr.parts[0]
        rest = expr.parts[1] if len(expr.parts) == 2 else Concat(expr.parts[1:])
        return any(
            accepts_by_definition(head, word[:i])
            and accepts_by_definition(rest, word[i:])
            for i in range(len(word) + 1)
        )
    return word == "" or any(
        accepts_by_definition(expr.inner, word[:i])
        and accepts_by_definition(expr, word[i:])
        for i in range(1, len(word) + 1)
    )


def random_tree(rng, depth):
    """Arbre brut, non normalisé (ε·a, ∅|a, a|a... sont possibles)."""
    if depth == 0 or rng.random() < 0.25:
        return rng.choice([Symbol("a"), Symbol("b"), EPSILON, EMPTY])
    kind = rng.choice(["union", "concat", "star"])
    if kind == "star":
        return Star(random_tree(rng, depth - 1))
    parts = tuple(random_tree(rng, depth - 1) for _ in range(rng.choice([2, 3])))
    return Union(parts) if kind == "union" else Concat(parts)


def trees(count=250, seed=49, depth=4):
    rng = random.Random(seed)
    return [random_tree(rng, depth) for _ in range(count)]


WORDS = list(all_words(4))


# ----------------------------------------------------------------------
# n°49 — dérivées
# ----------------------------------------------------------------------


def test_49_nullable_follows_definition():
    for tree in trees():
        assert tree.nullable() == accepts_by_definition(tree, "")


def test_49_derivative_language_is_the_quotient():
    """w ∈ L(∂ₐ r) ⇔ a·w ∈ L(r), sur des arbres bruts et une lettre hors
    de l'expression (c)."""
    for tree in trees():
        for letter in "abc":
            derived = tree.derivative(letter)
            for word in WORDS:
                assert derived.matches(word) == accepts_by_definition(
                    tree, letter + word
                ), (tree, letter, word)


def test_49_matches_follows_definition():
    for tree in trees(count=120, seed=7):
        for word in all_words(5):
            assert tree.matches(word) == accepts_by_definition(tree, word)


def test_49_derivative_is_in_normal_form():
    """Dériver une expression normalisée donne une expression normalisée :
    simplify() ne change rien (c'est ce qui rend l'ensemble des dérivées
    fini)."""
    for tree in trees():
        expr = tree.simplify()
        for letter in "ab":
            derived = expr.derivative(letter)
            assert derived == derived.simplify()


def test_49_simplify_keeps_language_and_is_idempotent():
    for tree in trees(count=150, seed=11):
        simple = tree.simplify()
        assert simple.simplify() == simple
        for word in WORDS:
            assert accepts_by_definition(simple, word) == (
                accepts_by_definition(tree, word)
            )


def test_49_concat_uses_the_tail_when_head_is_nullable():
    # (a|ε)b : b se lit même sans consommer le a
    assert parse("a?b").derivative("b") == EPSILON
    assert parse("a?b").derivative("a") == parse("b")
    # a*b
    assert parse("a*b").derivative("a") == parse("a*b")
    assert parse("a*b").derivative("b") == EPSILON
    # tête non annulable : la queue ne doit pas apparaître
    assert parse("ab").derivative("b") == EMPTY


def test_49_star_and_union_rules():
    assert parse("(ab)*").derivative("a") == parse("b(ab)*")
    assert parse("(ab)*").derivative("b") == EMPTY
    assert parse("ab|ac").derivative("a") == parse("b|c")
    assert parse("a|b").derivative("c") == EMPTY


def test_49_derivative_word_order_and_empty_word():
    expr = parse("abc")
    assert expr.derivative_word("ab") == parse("c")
    assert expr.derivative_word("ba") == EMPTY
    assert expr.derivative_word("") == expr
    assert expr.derivative_word("abc") == EPSILON


def test_49_closure_is_closed_and_complete():
    for text in ["(a|b)*abb", "a*b|c", "(ab|ba)*", "a(b|c)*d?"]:
        expr = parse(text)
        table = expr.derivative_closure()
        symbols = expr.symbols()
        assert next(iter(table)) == expr.simplify()
        for node, row in table.items():
            assert set(row) == symbols
            for letter, target in row.items():
                assert target in table
                assert target == node.derivative(letter)


def test_49_closure_sizes():
    assert len(parse("ab").derivative_closure()) == 4  # ab, b, ε, ∅
    assert len(parse("(a|b)*abb").derivative_closure()) == 4
    # 3e lettre avant la fin : 2³ états, tous distincts
    assert len(parse("(a|b)*a(a|b)(a|b)").derivative_closure()) == 8
    # l'alphabet demandé s'ajoute à celui de l'expression
    assert len(parse("a*").derivative_closure()) == 1
    assert len(parse("a*").derivative_closure("ab")) == 2


def test_49_parse_print_roundtrip():
    for tree in trees(count=200, seed=3):
        normal = tree.simplify()
        assert parse(str(normal)) == normal


def test_49_escapes_and_library_syntax():
    expr = parse(r"\*a\|")
    assert expr.symbols() == {"*", "a", "|"}
    assert str(expr) == r"\*a\|"
    assert parse("a?").to_string(lib=True) == "a?"
    assert parse("(ab)?").to_string(lib=True) == "(ab)?"
    assert parse("a|b").to_string(lib=True) == "a|b"
    assert EPSILON.to_string(lib=True) == ""
    assert str(EPSILON) == "ε"


def test_49_union_order_is_deterministic():
    assert str(parse("b|a|c")) == "a|b|c"
    assert parse("b|a") == parse("a|b")
    assert parse("a|a|b") == parse("b|a")


def test_49_size_and_symbols():
    assert parse("(a|b)*c").size() == 6  # concat, étoile, union, a, b, c
    assert parse("(a|b)*c").symbols() == {"a", "b", "c"}
    assert EMPTY.size() == 1


# ----------------------------------------------------------------------
# n°49 — automate des dérivées
# ----------------------------------------------------------------------


def test_49_derivative_dfa_recognises_the_expression():
    for tree in trees(count=80, seed=5):
        machine = ExtendedDFA.from_derivatives(tree, "ab")
        assert machine.is_complete()
        for word in all_words(5):
            assert machine.accepts_input(word) == accepts_by_definition(
                tree, word
            )


def test_49_derivative_dfa_structure():
    machine = ExtendedDFA.from_derivatives("(a|b)*abb")
    assert machine.initial_state == "(a|b)*abb"
    assert machine.input_symbols == {"a", "b"}
    assert machine.final_states == {"(a|b)*abb|ε"}
    assert len(machine.states) == 4
    assert machine.transitions["(a|b)*abb"] == {
        "a": "(a|b)*abb|bb",
        "b": "(a|b)*abb",
    }
    # le DFA des dérivées est minimal ici
    assert machine.is_minimal()


def test_49_derivative_dfa_sink_and_alphabet():
    machine = ExtendedDFA.from_derivatives("ab", "c")
    assert machine.input_symbols == {"a", "b", "c"}
    assert "∅" in machine.states  # puits explicite
    assert machine.transitions["∅"] == {"a": "∅", "b": "∅", "c": "∅"}
    assert machine.final_states == {"ε"}
    empty = ExtendedDFA.from_derivatives("∅", "a")
    assert empty.states == {"∅"} and empty.final_states == set()
    unit = ExtendedDFA.from_derivatives("ε")
    assert unit.input_symbols == set() and unit.accepts_input("")


def test_49_derivative_dfa_accepts_tree_or_text():
    assert ExtendedDFA.from_derivatives("a*b").language_equals(
        ExtendedDFA.from_derivatives(parse("a*b"))
    )
    assert len(parse("(a|b)*a(a|b)(a|b)").to_dfa().minimize().states) == 8


def test_49_constructors_normalise():
    assert parse("a**") == parse("a*")
    assert parse("(a*)*") == parse("a*")
    assert parse("ε*") == EPSILON
    assert parse("∅*") == EPSILON
    assert parse("(a|ε)*") == parse("a*")
    assert parse("(a|b|ε)*") == parse("(a|b)*")
    assert parse("a+") == Concat((Symbol("a"), Star(Symbol("a"))))
    assert parse("a?") == Union((Symbol("a"), EPSILON))
    assert parse("a|∅") == Symbol("a")
    assert parse("a∅b") == EMPTY
    assert parse("aεb") == parse("ab")
    assert parse("(ab)c") == parse("a(bc)")


@pytest.mark.parametrize("text", ["(a", "a)", "*a", "+", "a|*", "a\\", "(a|b"])
def test_49_syntax_errors(text):
    with pytest.raises(ValueError):
        parse(text)


def test_49_closure_starts_from_the_normalised_expression():
    raw = Concat((EPSILON, Symbol("a")))
    table = raw.derivative_closure()
    assert next(iter(table)) == Symbol("a")
    assert ExtendedDFA.from_derivatives(raw).initial_state == "a"


def test_49_distinct_derivatives_with_the_same_text_stay_distinct():
    """La lettre « ε » et le mot vide s'écrivent pareil : les états du DFA
    doivent rester distincts."""
    machine = ExtendedDFA.from_derivatives(Symbol("ε"))
    assert len(machine.states) == 3
    assert machine.accepts_input("ε")
    assert not machine.accepts_input("")
    assert not machine.accepts_input("εε")


# ----------------------------------------------------------------------
# n°50 — automate de Brzozowski
# ----------------------------------------------------------------------


def nth_last_a(n):
    """NFA du langage « la n-ième lettre avant la fin est un a »."""
    table = {"0": {"a": {"0", "1"}, "b": {"0"}}}
    for i in range(1, n):
        table[str(i)] = {"a": {str(i + 1)}, "b": {str(i + 1)}}
    return ExtendedNFA(
        states={str(i) for i in range(n + 1)},
        input_symbols={"a", "b"},
        transitions=table,
        initial_state="0",
        final_states={str(n)},
    )


def test_50_isomorphic_to_hopcroft_on_random_automata():
    for automaton in random_automata(200, seed=50):
        result = automaton.brzozowski_minimize()
        assert reference_isomorphic(result, automaton.minimize())


def test_50_language_is_preserved():
    for automaton in random_automata(80, seed=51):
        result = automaton.brzozowski_minimize()
        expected = ref_lang(automaton)
        assert frozenset(
            w for w in all_words(5) if reference_accepts(result, w)
        ) == expected


@pytest.mark.parametrize(
    "build, size",
    [
        (single, 1),        # langage vide : un seul puits
        (single_final, 2),  # {ε} : état final + puits
        (loop, 2),          # a*
        (line, 4),          # {ab}
        (messy, 3),         # état inaccessible et puits supprimés/fusionnés
        (even, 3),
        (twin, 5),
        (eps, 3),           # ε-NFA
        (nondet, 3),        # NFA non déterministe
        (gn, 3),            # GNFA
    ],
)
def test_50_known_sizes(build, size):
    result = build().brzozowski_minimize()
    assert len(result.states) == size
    assert isinstance(result, ExtendedDFA)


def test_50_result_shape():
    source = messy()
    result = source.brzozowski_minimize()
    assert result.states == set(range(len(result.states)))
    assert result.initial_state == 0
    assert result.input_symbols == source.input_symbols
    assert result.is_complete()
    assert result.is_minimal()
    assert result.language_equals(source)


def test_50_does_not_modify_the_source():
    source = nondet()
    before = (
        set(source.states),
        {q: {a: set(t) for a, t in row.items()}
         for q, row in source.transitions.items()},
        source.initial_state,
        set(source.final_states),
    )
    source.brzozowski_minimize()
    after = (
        set(source.states),
        {q: {a: set(t) for a, t in row.items()}
         for q, row in source.transitions.items()},
        source.initial_state,
        set(source.final_states),
    )
    assert before == after


def test_50_exponential_blowup_is_exact():
    """La n-ième lettre avant la fin demande 2ⁿ états, pas un de plus."""
    assert len(nth_last_a(3).brzozowski_minimize().states) == 8
    assert len(nth_last_a(2).brzozowski_minimize().states) == 4


def test_50_several_equivalent_final_states_are_merged():
    """Régression : plusieurs états finaux équivalents ne doivent pas laisser
    de doublon (piège de reverse() qui ajoute un état initial artificiel)."""
    machine = dfa(
        {
            "0": {"a": "1", "b": "2"},
            "1": {"a": "1", "b": "1"},
            "2": {"a": "2", "b": "2"},
        },
        {"1", "2"},
    )
    result = machine.brzozowski_minimize()
    assert len(result.states) == 2
    assert result.language_equals(machine)


def test_50_minimal_input_is_kept():
    machine = even()
    assert reference_isomorphic(
        machine.brzozowski_minimize(), machine.minimize()
    )
    assert len(machine.complete().states) == len(
        machine.brzozowski_minimize().states
    )


def test_50_reverse_subsets_reads_the_mirror_language():
    """reverse_subsets déterminise le miroir : initial = finaux, final =
    ensembles contenant l'ancien initial."""
    edges = [("0", "a", "1"), ("1", "b", "2")]  # langage {ab}
    start, table, accepting = reverse_subsets(edges, "0", {"2"}, "ab")
    assert start == frozenset({"2"})
    assert table[start]["b"] == frozenset({"1"})
    assert table[frozenset({"1"})]["a"] == frozenset({"0"})
    assert accepting == {frozenset({"0"})}
    assert table[frozenset()]["a"] == frozenset()  # puits complet


def test_50_reverse_subsets_follows_epsilon_backwards():
    # 0 -ε-> 1 -a-> 2 ; miroir : de 2 on lit a vers 1 puis ε vers 0
    edges = [("0", "", "1"), ("1", "a", "2")]
    start, table, accepting = reverse_subsets(edges, "0", {"2"}, "a")
    assert table[start]["a"] == frozenset({"0", "1"})
    assert frozenset({"0", "1"}) in accepting
