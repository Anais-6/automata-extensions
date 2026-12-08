"""Tranche 6b : lemme d'Arden (n°57) et systèmes d'équations rationnelles
associés à un automate (n°58).

Références indépendantes : plus petit et plus grand points fixes calculés
sur les mots courts (``fixed_point``) pour le lemme ; pour les systèmes,
langage de chaque état obtenu en relançant l'automate depuis cet état.
"""

import itertools

import pytest

from automata_extensions.arden import (
    EquationSystem,
    arden_lemma,
    has_unique_solution,
)
from automata_extensions.regex import EMPTY, EPSILON, Symbol, parse

from automata_samples import (
    all_words,
    dfa,
    diamond,
    eps,
    even,
    gn,
    line,
    loop,
    messy,
    random_automata,
    reference_accepts,
    single,
    single_final,
    twin,
)
from regex_samples import accepts_by_definition, trees

WORDS4 = list(all_words(4))


def lang(expr, words=WORDS4):
    return {w for w in words if accepts_by_definition(expr, w)}


def fixed_point(a, b, start, words=WORDS4):
    """Itérer S -> (a·S ∪ b) ∩ mots courts, depuis ``start``."""
    solution = set(start)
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


def from_state(automaton, state):
    """Copie de l'automate qui démarre en ``state``."""
    parameters = dict(automaton.input_parameters)
    parameters["initial_state"] = state
    return type(automaton)(**parameters)


# ----------------------------------------------------------------------
# n°57 — lemme d'Arden
# ----------------------------------------------------------------------


def test_57_unique_solution_when_a_is_not_nullable():
    """ε ∉ L(a) : le plus petit et le plus grand point fixe coïncident,
    donc la solution est unique."""
    for a, b in itertools.product(trees(14, seed=570, depth=2), repeat=2):
        if not has_unique_solution(a):
            continue
        smallest = fixed_point(a, b, set())
        assert fixed_point(a, b, set(WORDS4)) == smallest
        assert lang(arden_lemma(a, b)) == smallest


def test_57_nullable_a_gives_many_solutions():
    """ε ∈ L(a) : tous les mots courts forment encore une solution, a*·b
    reste la plus petite."""
    a, b = parse("a*"), parse("b")
    assert not has_unique_solution(a)
    assert fixed_point(a, b, set(WORDS4)) == set(WORDS4)
    assert lang(arden_lemma(a, b)) == fixed_point(a, b, set())
    assert lang(arden_lemma(a, b)) != set(WORDS4)


def test_57_predicate():
    assert has_unique_solution(Symbol("a"))
    assert has_unique_solution(EMPTY)
    assert not has_unique_solution(EPSILON)
    assert not has_unique_solution(parse("a*"))
    assert not has_unique_solution(parse("a?b?"))
    assert has_unique_solution(parse("ab*"))


def test_57_formula_and_degenerate_cases():
    a, b = Symbol("a"), Symbol("b")
    assert arden_lemma(a, b) == parse("a*b")
    assert arden_lemma(EMPTY, b) == b
    assert arden_lemma(a, EMPTY) == EMPTY
    assert arden_lemma(EPSILON, b) == b
    assert arden_lemma(parse("a|b"), parse("c")) == parse("(a|b)*c")
    assert arden_lemma(a, EPSILON) == parse("a*")


# ----------------------------------------------------------------------
# n°58 — système associé à un automate
# ----------------------------------------------------------------------


def test_58_system_of_a_chain():
    system = line().to_equation_system()
    assert system.variables == ("0", "1", "2")
    assert system.coefficient("0", "1") == Symbol("a")
    assert system.coefficient("1", "2") == Symbol("b")
    assert system.coefficient("0", "2") == EMPTY
    assert system.constant("2") == EPSILON and system.constant("0") == EMPTY
    assert system.to_text() == "0 = a 1\n1 = b 2\n2 = ε"
    assert str(system) == system.to_text()


def test_58_text_forms():
    system = dfa({"0": {"a": "0", "b": "1"}, "1": {}}, {"1"}).to_equation_system()
    assert system.to_text() == "0 = a 0 | b 1\n1 = ε"
    merged = dfa({"0": {"a": "1", "b": "1"}, "1": {}}, set()).to_equation_system()
    assert merged.to_text() == "0 = (a|b) 1\n1 = ∅"
    unit = eps().to_equation_system()
    assert unit.to_text() == "0 = 1\n1 = 0 | a 2\n2 = ε\n3 = ∅"


def test_58_solution_is_the_language_of_each_state():
    for automaton in random_automata(100, seed=580):
        solution = automaton.solve_equations()
        assert set(solution) == set(automaton.states)
        for state, expr in solution.items():
            machine = from_state(automaton, state)
            for word in WORDS4:
                assert accepts_by_definition(expr, word) == (
                    reference_accepts(machine, word)
                ), (state, word)


def test_58_solution_satisfies_the_system():
    """Chaque équation est vérifiée par la solution trouvée (substitution
    directe, mots courts)."""
    for automaton in random_automata(60, seed=581):
        system = automaton.to_equation_system()
        solution = system.solve()
        for i in system.variables:
            for word in WORDS4:
                lhs = accepts_by_definition(solution[i], word)
                rhs = accepts_by_definition(system.constant(i), word) or any(
                    accepts_by_definition(system.coefficient(i, j), word[:k])
                    and accepts_by_definition(solution[j], word[k:])
                    for j in system.variables
                    for k in range(len(word) + 1)
                )
                assert lhs == rhs, (i, word)


def test_58_order_and_reachable_only():
    machine = twin()
    system = machine.to_equation_system(["3", "1"])
    assert system.variables[:2] == ("3", "1")
    expected = {s: lang(e) for s, e in machine.solve_equations().items()}
    for order in itertools.permutations(["0", "1", "2", "3"]):
        solved = system.solve(order)
        assert {s: lang(e) for s, e in solved.items()} == expected
    forms = {str(system.solve(order)["0"])
             for order in itertools.permutations(["0", "1", "2", "3"])}
    assert len(forms) > 1  # l'ordre change la forme, pas le langage
    assert str(machine.solve_equations(["3"])["0"]) == "a(aa)*b(aa)*a"
    assert str(machine.solve_equations()["0"]) == "a(aa)*ba(aa)*"
    assert lang(machine.to_regex_arden(["3"])) == lang(machine.to_regex_arden())
    ghost = dfa({"0": {"a": "0"}, "z": {"b": "z"}}, {"0", "z"})
    tolerated = EquationSystem.from_automaton(
        ghost, order=["z"], reachable_only=True)
    assert tolerated.variables == ("0",)
    assert EquationSystem.from_automaton(ghost).variables == ("0", "z")
    only = EquationSystem.from_automaton(ghost, reachable_only=True)
    assert only.variables == ("0",)
    assert only.solve() == {"0": parse("a*")}


def test_58_generalized_and_epsilon_automata():
    expected = {"a" + "b" * n for n in range(4)}
    solution = gn().solve_equations()
    initial = gn().initial_state
    assert {w for w in WORDS4 if accepts_by_definition(
        solution[initial], w)} == {w for w in expected if len(w) <= 4}
    assert eps().to_regex_arden() == parse("a")


def test_58_trivial_automata():
    assert single().solve_equations() == {"0": EMPTY}
    assert single_final().solve_equations() == {"0": EPSILON}
    assert loop().solve_equations()["0"] == parse("a*")
    assert diamond().to_regex_arden() == parse("aa|ba")
    assert messy().to_regex_arden() == parse("a")
    assert even().to_regex_arden() == parse("a(aa)*a|ε")


def test_58_system_errors_and_immutability():
    machine = line()
    with pytest.raises(ValueError):
        machine.to_equation_system(["nope"])
    with pytest.raises(ValueError):
        machine.to_equation_system(["1", "1"])
    system = machine.to_equation_system()
    with pytest.raises(ValueError):
        system.solve(["nope"])
    with pytest.raises(ValueError):
        system.solve(["1", "1"])
    with pytest.raises(AttributeError):
        system.variables = ()
    assert system == machine.to_equation_system()
    assert hash(system) == hash(machine.to_equation_system())


def test_58_of_validates_and_drops_empty_terms():
    system = EquationSystem.of(
        ["X", "Y"],
        {("X", "Y"): Symbol("a"), ("Y", "X"): EMPTY},
        {"X": EPSILON, "Y": EMPTY},
    )
    assert system.terms == ((("X", "Y"), Symbol("a")),)
    both = EquationSystem.of(
        ["X", "Y"], {("Y", "X"): Symbol("b"), ("X", "Y"): Symbol("a")}, {})
    assert [key for key, _ in both.terms] == [("X", "Y"), ("Y", "X")]
    assert system.constants == (("X", EPSILON),)
    for bad in [
        (["X", "X"], {}, {}),
        (["X"], {("X", "Z"): EPSILON}, {}),
        (["X"], {("Z", "X"): EPSILON}, {}),
        (["X"], {}, {"Z": EPSILON}),
    ]:
        with pytest.raises(ValueError):
            EquationSystem.of(*bad)


def test_58_mutual_recursion_by_hand():
    a, b = Symbol("a"), Symbol("b")
    system = EquationSystem.of(
        ["X", "Y"], {("X", "Y"): a, ("Y", "X"): b}, {"X": EPSILON}
    )
    solution = system.solve()
    assert lang(solution["X"]) == {"", "ab", "abab"}
    assert lang(solution["Y"]) == {"b", "bab"}
    reverse = system.solve(["Y", "X"])
    assert lang(reverse["X"]) == lang(solution["X"])
