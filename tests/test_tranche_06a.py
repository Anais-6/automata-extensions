"""Tranche 6a : automate <-> grammaire régulière (n°55), arbres de
dérivation (n°56).

Références indépendantes du code testé : énumération des mots d'une
grammaire linéaire par dérivation brute (``brute_words``), prédicats
écrits à la main pour les langages classiques (a^n b^n, parenthèses,
palindromes), et vérificateurs d'arbres et de dérivations
(``valid_tree``, ``valid_derivation``) qui ne passent pas par ``parse``.
"""

import itertools
import random

import pytest

from automata_extensions import (
    ContextFreeGrammar,
    Grammar,
    Leaf,
    Node,
    ParseTree,
    RegularGrammar,
)

from automata_samples import (
    dfa,
    eps,
    gn,
    line,
    nondet,
    random_automata,
    ref_lang,
    single,
    single_final,
)

# ----------------------------------------------------------------------
# Références
# ----------------------------------------------------------------------


def words_over(alphabet, size):
    for n in range(size + 1):
        for letters in itertools.product(alphabet, repeat=n):
            yield "".join(letters)


def brute_words(grammar, size):
    """Mots terminaux de longueur ≤ size d'une grammaire linéaire, par
    exploration de toutes les formes sentencielles (le nombre de
    terminaux ne décroît jamais, donc on peut couper)."""
    start = (grammar.start,)
    seen, todo, found = {start}, [start], set()
    while todo:
        form = todo.pop()
        places = [k for k, s in enumerate(form) if s in grammar.variables]
        if not places:
            found.add("".join(form))
            continue
        k = places[0]
        for lhs, rhs in grammar.productions:
            if lhs != form[k]:
                continue
            new = form[:k] + rhs + form[k + 1:]
            terminals = sum(1 for s in new if s in grammar.terminals)
            if terminals <= size and new not in seen:
                seen.add(new)
                todo.append(new)
    return found


def valid_tree(grammar, node):
    """Chaque nœud est une production de la grammaire, les feuilles sont
    des terminaux (ou ε pour une production vide)."""
    if isinstance(node, Leaf):
        return node.symbol in grammar.terminals
    if node.children == (Leaf("ε"),):
        rule = (node.symbol, ())
    else:
        rule = (node.symbol, tuple(k.symbol for k in node.children))
    return rule in grammar.productions and all(
        valid_tree(grammar, kid) if isinstance(kid, Node)
        else kid.symbol in grammar.terminals or kid == Leaf("ε")
        for kid in node.children
    )


def valid_derivation(grammar, steps, word, leftmost):
    if steps[0] != (grammar.start,) or steps[-1] != tuple(word):
        return False
    for before, after in zip(steps, steps[1:]):
        places = [k for k, s in enumerate(before) if s in grammar.variables]
        if not places:
            return False
        k = places[0] if leftmost else places[-1]
        if not any(
            before[:k] + rhs + before[k + 1:] == after
            for lhs, rhs in grammar.productions
            if lhs == before[k]
        ):
            return False
    return True


def is_anbn(w):
    n = len(w) // 2
    return w == "a" * n + "b" * n


def is_balanced(w):
    depth = 0
    for c in w:
        depth += 1 if c == "(" else -1
        if depth < 0:
            return False
    return depth == 0


CASES = {
    "anbn": ("S -> aSb | ε", "ab", is_anbn),
    "balanced": ("S -> SS | (S) | ε", "()", is_balanced),
    "palindromes": ("S -> aSa | bSb | a | b | ε", "ab", lambda w: w == w[::-1]),
    "nullable_pairs": ("S -> SS | a | ε", "a", lambda w: True),
    "unit_cycle": ("S -> A | a\nA -> S | b", "ab", lambda w: w in ("a", "b")),
}


def random_regular(rng, side):
    """Grammaire linéaire aléatoire avec des mots dans les règles."""
    rules = []
    for lhs in "SAB":
        for _ in range(rng.choice([1, 2, 3])):
            word = tuple(rng.choice("ab") for _ in range(rng.choice([0, 1, 2])))
            tail = (rng.choice("SAB"),) if rng.random() < 0.6 else ()
            rules.append((lhs, word + tail if side == "right" else tail + word))
    return RegularGrammar("SAB", "ab", rules, "S")


# ----------------------------------------------------------------------
# Grammar : validation, immutabilité, texte
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        ({"S"}, {"S"}, [], "S"),                       # non disjoints
        ({"S"}, {"a"}, [("S", ("x",))], "S"),          # symbole inconnu
        ({"S"}, {"a"}, [("T", ("a",))], "S"),          # partie gauche inconnue
        ({"S"}, {"a"}, [], "T"),                       # axiome inconnu
        ({"S"}, {"ε"}, [], "S"),                       # ε réservé
    ],
)
def test_grammar_validation(args):
    with pytest.raises(ValueError):
        ContextFreeGrammar(*args)


def test_grammar_is_immutable_hashable_and_deduplicated():
    grammar = ContextFreeGrammar(
        {"S"}, {"a"}, [("S", ("a",)), ("S", ("a",)), ("S", ())], "S"
    )
    assert grammar.productions == (("S", ("a",)), ("S", ()))
    with pytest.raises(AttributeError):
        grammar.start = "T"
    with pytest.raises(AttributeError):
        del grammar.start
    twin = ContextFreeGrammar({"S"}, {"a"}, [("S", ()), ("S", ("a",))], "S")
    assert grammar == twin and hash(grammar) == hash(twin)
    assert grammar != ContextFreeGrammar({"S"}, {"a"}, [("S", ())], "S")
    other_start = ContextFreeGrammar(
        {"S", "T"}, {"a"}, [("S", ("a",)), ("T", ("a",))], "S")
    assert other_start != ContextFreeGrammar(
        {"S", "T"}, {"a"}, [("S", ("a",)), ("T", ("a",))], "T")
    assert isinstance(grammar.variables, frozenset)


def test_text_round_trip_and_rendering():
    grammar = ContextFreeGrammar.from_text("S -> aS | b")
    assert grammar.to_text() == "S -> a S | b"
    assert str(grammar) == grammar.to_text()
    assert ContextFreeGrammar.from_text("S -> ε").to_text() == "S -> ε"
    for text, _, _ in CASES.values():
        parsed = ContextFreeGrammar.from_text(text)
        assert ContextFreeGrammar.from_text(parsed.to_text()) == parsed


def test_from_text_details():
    grammar = ContextFreeGrammar.from_text("A -> a A b |\nS -> A", start="S")
    assert grammar.start == "S"
    assert ("A", ()) in grammar.productions  # alternative vide = ε
    assert grammar.variables == {"A", "S"} and grammar.terminals == {"a", "b"}
    spaced = ContextFreeGrammar.from_text("S -> a  S  b | ε")
    assert ("S", ("a", "S", "b")) in spaced.productions
    assert isinstance(RegularGrammar.from_text("S -> aS | b"), RegularGrammar)
    for bad in ["", "S aS", "AB -> a", "S -> aS\nnonsense"]:
        with pytest.raises(ValueError):
            ContextFreeGrammar.from_text(bad)


def test_linearity_classification():
    right = Grammar.from_text("S -> abS | c | ε")
    left = Grammar.from_text("S -> Sab | c")
    both = Grammar.from_text("S -> ab | ε")
    neither = Grammar.from_text("S -> aSb | ε")
    assert (right.is_right_linear(), right.is_left_linear()) == (True, False)
    assert (left.is_right_linear(), left.is_left_linear()) == (False, True)
    assert (both.is_right_linear(), both.is_left_linear()) == (True, True)
    assert (neither.is_right_linear(), neither.is_left_linear()) == (False, False)
    mixed = Grammar.from_text("S -> aA\nA -> Sb | b")
    assert not mixed.is_right_linear() and not mixed.is_left_linear()
    with pytest.raises(ValueError):
        RegularGrammar.from_text("S -> aSb | ε")
    with pytest.raises(ValueError):
        RegularGrammar.from_text("S -> aA\nA -> Sb | b")


# ----------------------------------------------------------------------
# n°55 — automate -> grammaire
# ----------------------------------------------------------------------


def test_55_right_grammar_generates_the_language():
    for automaton in random_automata(120, seed=55):
        grammar = automaton.to_right_grammar()
        assert grammar.is_right_linear()
        assert brute_words(grammar, 5) == ref_lang(automaton)


def test_55_left_grammar_generates_the_language():
    for automaton in random_automata(120, seed=56):
        grammar = automaton.to_left_grammar()
        assert grammar.is_left_linear()
        assert brute_words(grammar, 5) == ref_lang(automaton)


def test_55_exact_grammars_of_a_chain():
    right = line().to_right_grammar()
    assert right.start == "0"
    assert set(right.productions) == {
        ("0", ("a", "1")), ("1", ("b", "2")), ("2", ()),
    }
    left = line().to_left_grammar()
    assert set(left.productions) == {
        ("0", ()), ("1", ("0", "a")), ("2", ("1", "b")), ("S", ("2",)),
    }
    assert left.start == "S" and left.variables == {"0", "1", "2", "S"}
    assert not left.is_right_linear()
    assert line().to_grammar() == right


def test_55_epsilon_edges_become_unit_rules():
    machine = eps()
    right = machine.to_right_grammar()
    assert any(len(rhs) == 1 and rhs[0] in right.variables
               for _, rhs in right.productions)
    assert brute_words(right, 4) == {
        w for w in words_over("ab", 4) if w in ref_lang(machine)
    }


def test_55_variable_names_never_clash_with_terminals():
    machine = dfa({"a": {"a": "b", "b": "a"}, "b": {"a": "b", "b": "b"}},
                  {"b"}, initial="a", symbols="ab")
    for grammar in (machine.to_right_grammar(), machine.to_left_grammar()):
        assert not grammar.variables & grammar.terminals
        assert brute_words(grammar, 5) == ref_lang(machine)
    assert machine.to_right_grammar().start == "a'"


def test_55_generalized_input():
    expected = {"a" + "b" * n for n in range(5)}
    for grammar in (gn().to_right_grammar(), gn().to_left_grammar()):
        assert brute_words(grammar, 5) == expected


def test_55_does_not_modify_the_automaton():
    machine = nondet()
    before = (set(machine.states), dict(machine.transitions))
    machine.to_right_grammar()
    machine.to_left_grammar()
    assert before == (set(machine.states), dict(machine.transitions))


def test_55_chain_states_never_clash_with_variables():
    grammar = RegularGrammar(
        {"S", "S.1", "$"}, {"a", "b"},
        [("S", ("a", "b", "a", "S.1")), ("S.1", ("b", "b", "$")),
         ("$", ("a", "a"))], "S")
    nfa = grammar.to_nfa()
    assert {w for w in words_over("ab", 7) if nfa.accepts_input(w)} == {
        "ababbaa"}


def test_55_new_axiom_avoids_existing_names():
    machine = dfa({"S": {"a": "S"}}, {"S"}, initial="S", symbols="a")
    grammar = machine.to_left_grammar()
    assert grammar.start == "S'" and grammar.variables == {"S", "S'"}
    assert brute_words(grammar, 3) == {"", "a", "aa", "aaa"}
    upper = dfa({"0": {"S": "0"}}, {"0"}, symbols="S").to_left_grammar()
    assert upper.start == "S'"
    assert brute_words(upper, 2) == {"", "S", "SS"}


def test_55_state_with_empty_name():
    machine = dfa({"": {"a": ""}}, {""}, initial="", symbols="a")
    grammar = machine.to_right_grammar()
    assert grammar.start == "_" and not grammar.variables & grammar.terminals
    assert brute_words(grammar, 3) == {"", "a", "aa", "aaa"}


def test_55_trivial_automata():
    assert brute_words(single().to_right_grammar(), 3) == set()
    assert brute_words(single_final().to_left_grammar(), 3) == {""}
    nothing = dfa({"0": {"a": "0"}}, set(), symbols="a").to_left_grammar()
    assert nothing.productions == (("0", ()), ("0", ("0", "a")))
    assert brute_words(nothing, 3) == set()


# ----------------------------------------------------------------------
# n°55 — grammaire -> automate
# ----------------------------------------------------------------------


@pytest.mark.parametrize("side", ["right", "left"])
def test_55_grammar_to_nfa_language(side):
    rng = random.Random(550 if side == "right" else 551)
    for _ in range(120):
        grammar = random_regular(rng, side)
        nfa = grammar.to_nfa()
        accepted = {w for w in words_over("ab", 5) if nfa.accepts_input(w)}
        assert accepted == brute_words(grammar, 5), grammar.to_text()


def test_55_words_in_rules_and_left_linear_form():
    right = RegularGrammar.from_text("S -> abS | c")
    assert right.to_nfa().accepts_input("ababc")
    assert not right.to_nfa().accepts_input("aba")
    left = RegularGrammar.from_text("S -> Sab | c")
    nfa = left.to_nfa()
    assert [w for w in ["c", "cab", "cabab", "abc", "ab", ""]
            if nfa.accepts_input(w)] == ["c", "cab", "cabab"]
    assert nfa.input_symbols == {"a", "b", "c"}


def test_55_roundtrip_automaton_grammar_automaton():
    for automaton in random_automata(80, seed=552):
        for grammar in (automaton.to_right_grammar(),
                        automaton.to_left_grammar()):
            nfa = grammar.to_nfa()
            assert {w for w in words_over("ab", 5)
                    if nfa.accepts_input(w)} == ref_lang(automaton)


def test_55_to_dfa_is_minimal_and_complete():
    grammar = RegularGrammar.from_text("S -> aS | bT\nT -> bT | ε")
    machine = grammar.to_dfa()
    assert len(machine.states) == 3  # S, T et le puits
    assert machine.is_complete() and machine.is_minimal()
    assert [w for w in ["b", "ab", "aabb", "", "a", "ba"]
            if machine.accepts_input(w)] == ["b", "ab", "aabb"]


def test_55_empty_language_and_epsilon_grammars():
    nothing = RegularGrammar({"S"}, {"a"}, [], "S")
    assert not any(nothing.to_nfa().accepts_input(w) for w in "a aa".split())
    assert not nothing.to_nfa().accepts_input("")
    assert len(nothing.to_dfa().states) == 1
    only_epsilon = RegularGrammar.from_text("S -> ε")
    assert only_epsilon.to_nfa().accepts_input("")


# ----------------------------------------------------------------------
# n°56 — arbres de dérivation
# ----------------------------------------------------------------------


@pytest.mark.parametrize("name", list(CASES))
def test_56_parse_agrees_with_the_language(name):
    text, alphabet, predicate = CASES[name]
    grammar = ContextFreeGrammar.from_text(text)
    for word in words_over(alphabet, 6):
        tree = grammar.parse(word)
        if predicate(word):
            assert tree is not None, word
            assert tree.root.symbol == grammar.start
            assert tree.word() == word
            assert valid_tree(grammar, tree.root)
        else:
            assert tree is None, word
        assert grammar.generates(word) == predicate(word)


def test_56_expression_grammar():
    grammar = ContextFreeGrammar.from_text(
        "E -> E+T | T\nT -> T*F | F\nF -> (E) | a"
    )
    for word in ["a", "a+a", "a*a+a", "(a)", "((a))+a*a", "a*(a+a)"]:
        tree = grammar.parse(word)
        assert tree is not None and valid_tree(grammar, tree.root)
        assert tree.word() == word
    for word in ["", "a+", "+a", "aa", "()", "a(a)", "(a", "a)"]:
        assert grammar.parse(word) is None
    tree = grammar.parse("a+a*a")
    # * lie plus fort que + : le produit est sous le terme de droite
    assert str(tree) == "E(E(T(F(a))) + T(T(F(a)) * F(a)))"
    assert tree.depth() == 4
    assert ("E", ("E", "+", "T")) in tree.productions()


def test_56_derivations_are_valid():
    for name, (text, alphabet, predicate) in CASES.items():
        grammar = ContextFreeGrammar.from_text(text)
        for word in words_over(alphabet, 5):
            left = grammar.leftmost_derivation(word)
            right = grammar.rightmost_derivation(word)
            if not predicate(word):
                assert left is None and right is None
                continue
            assert valid_derivation(grammar, left, word, True), (name, word)
            assert valid_derivation(grammar, right, word, False), (name, word)
            assert grammar.derive(word) == left


def test_56_known_derivations():
    grammar = ContextFreeGrammar.from_text("S -> aSb | ε")
    assert grammar.leftmost_derivation("aabb") == [
        ("S",), ("a", "S", "b"), ("a", "a", "S", "b", "b"),
        ("a", "a", "b", "b"),
    ]
    assert grammar.derive("") == [("S",), ()]
    assert grammar.leftmost_derivation("aab") is None
    both = ContextFreeGrammar.from_text("S -> AB\nA -> a\nB -> b")
    assert both.leftmost_derivation("ab") == [
        ("S",), ("A", "B"), ("a", "B"), ("a", "b")]
    assert both.rightmost_derivation("ab") == [
        ("S",), ("A", "B"), ("A", "b"), ("a", "b")]
    # l'ordre des productions suit la dérivation gauche
    assert both.parse("ab").productions() == [
        ("S", ("A", "B")), ("A", ("a",)), ("B", ("b",))]


def test_56_tree_and_productions_round_trip():
    grammar = ContextFreeGrammar.from_text(CASES["palindromes"][0])
    for word in words_over("ab", 5):
        tree = grammar.parse(word)
        if tree is None:
            continue
        assert grammar.tree_from_productions(tree.productions()) == tree
        assert len(tree.productions()) == sum(
            1 for _ in _internal(tree.root))


def _internal(node):
    if isinstance(node, Node):
        yield node
        for kid in node.children:
            yield from _internal(kid)


def test_56_tree_from_productions_errors():
    grammar = ContextFreeGrammar.from_text("S -> aSb | ε")
    good = [("S", ("a", "S", "b")), ("S", ())]
    assert grammar.tree_from_productions(good).word() == "ab"
    for bad in [
        [("S", ("a", "S", "b"))],                      # trop courte
        good + [("S", ())],                            # trop longue
        [("S", ("b",)), ("S", ())],                    # production inconnue
        [("S", ("a", "S", "b")), ("A", ())],           # mauvaise variable
        [("S", ("a",))],                               # complète mais inconnue
    ]:
        with pytest.raises(ValueError):
            grammar.tree_from_productions(bad)
    ordered = ContextFreeGrammar.from_text("S -> AB\nA -> a\nB -> b")
    with pytest.raises(ValueError):  # B appliquée à la place de A
        ordered.tree_from_productions(
            [("S", ("A", "B")), ("B", ("b",)), ("A", ("a",))])


def test_56_tree_accessors():
    grammar = ContextFreeGrammar.from_text("S -> aSb | ε")
    tree = grammar.parse("ab")
    assert isinstance(tree, ParseTree)
    assert str(tree) == "S(a S(ε) b)"
    assert tree.word() == "ab"
    assert tree.depth() == 2
    assert tree.size() == 5
    assert tree.productions() == [("S", ("a", "S", "b")), ("S", ())]
    empty = grammar.parse("")
    assert empty.word() == "" and empty.depth() == 1
    assert str(empty) == "S(ε)"


def test_56_dot_export():
    tree = ContextFreeGrammar.from_text("S -> aSb | ε").parse("aabb")
    dot = tree.to_dot()
    assert dot.startswith("digraph") and dot.rstrip().endswith("}")
    assert dot.count("label=") == tree.size()
    assert dot.count("->") == tree.size() - 1
    assert dot.count("shape=box") == 5   # a a b b et ε
    quoted = ContextFreeGrammar.from_text('S -> "').parse('"').to_dot()
    assert 'label="\\""' in quoted


def test_56_first_production_wins_and_parse_is_deterministic():
    grammar = ContextFreeGrammar.from_text("S -> A | B\nA -> a\nB -> a")
    assert str(grammar.parse("a")) == "S(A(a))"
    assert grammar.parse("a") == grammar.parse("a")


def test_56_infinitely_ambiguous_grammars_terminate():
    grammar = ContextFreeGrammar.from_text("S -> SS | a | ε\nA -> A")
    tree = grammar.parse("aa")
    assert tree.word() == "aa" and valid_tree(grammar, tree.root)
    assert grammar.parse("") is not None
    assert grammar.parse("b") is None


def test_56_multi_character_symbols_and_iterables():
    grammar = ContextFreeGrammar(
        {"Expr", "Num"}, {"1", "+"},
        [("Expr", ("Expr", "+", "Num")), ("Expr", ("Num",)), ("Num", ("1",))],
        "Expr",
    )
    tree = grammar.parse(["1", "+", "1"])
    assert tree.word() == "1+1" and valid_tree(grammar, tree.root)
    assert grammar.parse(("1", "+")) is None


def test_56_nullable_variables_and_min_yield():
    grammar = ContextFreeGrammar.from_text("S -> AB | a\nA -> ε | a\nB -> A A")
    assert grammar.nullable_variables() == {"S", "A", "B"}
    assert grammar.min_yield() == {"S": 0, "A": 0, "B": 0}
    cyclic = ContextFreeGrammar.from_text("S -> aS | b\nA -> A")
    assert cyclic.nullable_variables() == frozenset()
    assert cyclic.min_yield()["S"] == 1
    assert cyclic.min_yield()["A"] == float("inf")
    assert ContextFreeGrammar.from_text("S -> SS | a | ε").nullable_variables() == {"S"}
