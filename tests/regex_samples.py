"""Expressions de référence partagées par les tests (sans dérivées)."""

import random

from automata_extensions.regex import (
    EMPTY,
    EPSILON,
    Concat,
    Empty,
    Epsilon,
    Star,
    Symbol,
    Union,
)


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
