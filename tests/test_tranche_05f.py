"""Tranche 5f : automate -> regex par élimination (n°53) et par équations
d'Arden (n°54), avec le lemme d'Arden (n°57) et la résolution de systèmes
(n°58) sur lesquels cette dernière s'appuie.

Les expressions obtenues sont jugées par ``accepts_by_definition`` (sans
dérivées ni automates) face à la simulation ``reference_accepts``.
"""

import itertools

import pytest

from automata_extensions.arden import arden_lemma, solve_system
from automata_extensions.fa import ExtendedDFA
from automata_extensions.regex import (
    EMPTY,
    EPSILON,
    Concat,
    Symbol,
    Union,
    parse,
)

from automata_samples import (
    all_words,
    diamond,
    dfa,
    eps,
    even,
    gn,
    line,
    loop,
    messy,
    nondet,
    random_automata,
    reference_accepts,
    run_from,
    single,
    single_final,
    twin,
)
from regex_samples import accepts_by_definition, trees

WORDS5 = list(all_words(5))


def same_language(expr, automaton, words=WORDS5):
    return all(
        accepts_by_definition(expr, w) == reference_accepts(automaton, w)
        for w in words
    )


def lang(expr, words=WORDS5):
    return {w for w in words if accepts_by_definition(expr, w)}


# ----------------------------------------------------------------------
# n°53 — élimination d'états
# ----------------------------------------------------------------------


def test_53_language_on_random_automata():
    for automaton in random_automata(200, seed=53):
        assert same_language(
            automaton.to_regex_elimination(), automaton
        ), automaton


@pytest.mark.parametrize(
    "build, text",
    [
        (single, "∅"),
        (single_final, "ε"),
        (loop, "a*"),
        (line, "ab"),
        (diamond, "aa|ba"),
        (messy, "a"),   # puits et état inaccessible disparaissent
        (eps, "a"),     # ε-cycle
        (even, "(aa)*"),
    ],
)
def test_53_known_expressions(build, text):
    assert build().to_regex_elimination() == parse(text)


def test_53_generalized_input():
    expr = gn().to_regex_elimination()
    assert lang(expr) == {"a" + "b" * n for n in range(5)}


def test_53_roundtrip_from_expressions():
    for tree in trees(count=80, seed=531):
        machine = ExtendedDFA.from_derivatives(tree, "ab")
        result = machine.to_regex_elimination()
        assert lang(result, list(all_words(4))) == lang(
            tree, list(all_words(4))
        )


def test_53_order_changes_the_form_not_the_language():
    machine = twin()
    expected = lang(machine.to_regex_elimination())
    assert expected  # le langage n'est pas vide
    forms = set()
    for order in itertools.permutations(["0", "1", "2", "3"]):
        result = machine.to_regex_elimination(order)
        forms.add(str(result))
        assert lang(result) == expected
    assert len(forms) > 1
    assert lang(machine.to_regex_elimination(["2"])) == expected  # préfixe


def test_53_bad_orders():
    with pytest.raises(ValueError):
        line().to_regex_elimination(["nope"])
    with pytest.raises(ValueError):
        line().to_regex_elimination(["1", "1"])


def test_53_reserved_symbols():
    for symbol in ["*", "|", "ε", "∅", "("]:
        machine = dfa({"0": {symbol: "0"}}, {"0"}, symbols=symbol)
        with pytest.raises(ValueError):
            machine.to_regex_elimination()


def test_53_does_not_modify_the_source():
    machine = nondet()
    before = (set(machine.states), dict(machine.transitions))
    machine.to_regex_elimination()
    assert before == (set(machine.states), dict(machine.transitions))


def test_53_to_regex_dispatch():
    machine = even()  # les deux méthodes donnent ici des formes différentes
    assert machine.to_regex_elimination() != machine.to_regex_arden()
    assert machine.to_regex() == machine.to_regex_elimination()
    assert machine.to_regex("arden") == machine.to_regex_arden()
    with pytest.raises(ValueError):
        machine.to_regex("magic")


# ----------------------------------------------------------------------
# n°54 — système d'équations
# ----------------------------------------------------------------------


def test_54_language_on_random_automata():
    for automaton in random_automata(200, seed=54):
        assert same_language(
            automaton.to_regex_arden(), automaton
        ), automaton


@pytest.mark.parametrize(
    "build, text",
    [
        (single, "∅"),
        (single_final, "ε"),
        (loop, "a*"),
        (line, "ab"),
        (diamond, "aa|ba"),
        (messy, "a"),
        (eps, "a"),
        (twin, "a(aa)*ba(aa)*"),
    ],
)
def test_54_known_expressions(build, text):
    assert build().to_regex_arden() == parse(text)


def test_54_generalized_input_and_epsilon_edges():
    assert lang(gn().to_regex_arden()) == {"a" + "b" * n for n in range(5)}
    assert same_language(eps().to_regex_arden(), eps())


def test_54_unreachable_states_are_ignored():
    machine = dfa({"0": {"a": "0"}, "z": {"b": "z"}}, {"0", "z"})
    assert machine.to_regex_arden() == parse("a*")


def test_54_any_character_is_a_letter():
    machine = dfa(
        {"0": {"*": "1", "|": "0"}, "1": {}}, {"1"}, symbols="*|"
    )
    expr = machine.to_regex_arden()
    assert expr.symbols() == {"*", "|"}
    assert accepts_by_definition(expr, "||*")
    assert not accepts_by_definition(expr, "*|")


def test_54_roundtrip_from_expressions():
    for tree in trees(count=80, seed=541):
        machine = ExtendedDFA.from_derivatives(tree, "ab")
        result = machine.to_regex_arden()
        assert lang(result, list(all_words(4))) == lang(
            tree, list(all_words(4))
        )


def test_54_order_and_errors():
    machine = twin()
    expected = lang(machine.to_regex_arden())
    for order in itertools.permutations(["0", "1", "2", "3"]):
        assert lang(machine.to_regex_arden(order)) == expected
    assert lang(machine.to_regex_arden(["3"])) == expected
    with pytest.raises(ValueError):
        machine.to_regex_arden(["nope"])
    with pytest.raises(ValueError):
        machine.to_regex_arden(["1", "1"])
    # un état connu mais inaccessible est toléré
    unreachable = dfa({"0": {"a": "0"}, "z": {}}, {"0"})
    assert unreachable.to_regex_arden(["z"]) == parse("a*")


def test_54_agrees_with_elimination():
    for tree in trees(count=60, seed=542):
        machine = ExtendedDFA.from_derivatives(tree, "ab")
        words = list(all_words(4))
        assert lang(machine.to_regex_arden(), words) == lang(
            machine.to_regex_elimination(), words
        )


# ----------------------------------------------------------------------
# n°57 — lemme d'Arden
# ----------------------------------------------------------------------


def smallest_solution(a, b, words):
    """Plus petit point fixe de X = aX ∪ b, calculé sur les mots donnés."""
    solution = set()
    while True:
        new = {
            w for w in words
            if accepts_by_definition(b, w)
            or any(
                accepts_by_definition(a, w[:i]) and w[i:] in solution
                for i in range(len(w) + 1)
            )
        }
        if new == solution:
            return solution
        solution = new


def test_57_formula_and_degenerate_cases():
    a, b = Symbol("a"), Symbol("b")
    assert arden_lemma(a, b) == parse("a*b")
    assert arden_lemma(EMPTY, b) == b
    assert arden_lemma(a, EMPTY) == EMPTY
    assert arden_lemma(EPSILON, b) == b
    assert arden_lemma(parse("a*"), b) == parse("a*b")


def test_57_is_the_smallest_solution():
    words = list(all_words(4))
    for a, b in itertools.product(trees(14, seed=57, depth=2), repeat=2):
        solution = arden_lemma(a, b)
        assert lang(solution, words) == smallest_solution(a, b, words)


def test_57_is_a_solution():
    words = list(all_words(4))
    for a, b in itertools.product(trees(12, seed=58, depth=2), repeat=2):
        x = arden_lemma(a, b)
        both = Union((Concat((a, x)), b))
        assert lang(x, words) == lang(both, words)


# ----------------------------------------------------------------------
# n°58 — systèmes d'équations
# ----------------------------------------------------------------------


def system_of(automaton):
    """Système Xq = ∪ a·Xr ∪ [ε si q final], écrit à la main."""
    coefficients = {}
    for q, row in automaton.transitions.items():
        for a, r in row.items():
            coefficients[(q, r)] = (
                Symbol(a)
                if (q, r) not in coefficients
                else Union((coefficients[(q, r)], Symbol(a)))
            )
    constants = {q: EPSILON for q in automaton.final_states}
    return list(automaton.states), coefficients, constants


def test_58_solution_is_the_language_of_each_state():
    for automaton in random_automata(120, seed=580):
        if not isinstance(automaton, ExtendedDFA):
            continue
        variables, coefficients, constants = system_of(automaton)
        solution = solve_system(sorted(variables), coefficients, constants)
        assert set(solution) == set(variables)
        for state in variables:
            for word in all_words(4):
                assert accepts_by_definition(
                    solution[state], word
                ) == run_from(automaton, state, word)


def test_58_order_does_not_change_the_language():
    machine = twin()
    variables, coefficients, constants = system_of(machine)
    reference = None
    for order in itertools.permutations(sorted(variables)):
        solution = solve_system(order, coefficients, constants)
        current = {s: lang(e, list(all_words(4))) for s, e in solution.items()}
        reference = reference or current
        assert current == reference


def test_58_mutual_recursion():
    a, b = Symbol("a"), Symbol("b")
    # X = aY ∪ ε ; Y = bX
    solution = solve_system(
        ["X", "Y"], {("X", "Y"): a, ("Y", "X"): b}, {"X": EPSILON}
    )
    assert lang(solution["X"]) == {"ab" * n for n in range(3)}
    assert lang(solution["Y"]) == {"b" + "ab" * n for n in range(3)}


def test_58_missing_pieces_default_to_empty():
    assert solve_system([], {}, {}) == {}
    assert solve_system(["X"], {}, {}) == {"X": EMPTY}
    assert solve_system(["X", "Y"], {}, {"Y": EPSILON}) == {
        "X": EMPTY,
        "Y": EPSILON,
    }
    simple = solve_system(
        ["X", "Y"],
        {("X", "Y"): Symbol("a")},
        {"Y": EPSILON},
    )
    assert simple["X"] == Symbol("a")


def test_58_errors():
    with pytest.raises(ValueError):
        solve_system(["X", "X"], {}, {})
    with pytest.raises(ValueError):
        solve_system(["X"], {("X", "Y"): EPSILON}, {})
    with pytest.raises(ValueError):
        solve_system(["X"], {("Z", "X"): EPSILON}, {})
    with pytest.raises(ValueError):
        solve_system(["X"], {}, {"Y": EPSILON})
