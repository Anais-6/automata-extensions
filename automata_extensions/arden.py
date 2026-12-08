"""Lemme d'Arden et systèmes d'équations rationnelles.

Une équation rationnelle a la forme ``X = A·X ∪ B`` où A et B sont des
expressions rationnelles. Le lemme d'Arden en donne la plus petite
solution : ``X = A*·B`` (la seule si ε ∉ L(A)). Un système
``Xᵢ = Σⱼ Aᵢⱼ·Xⱼ ∪ Bᵢ`` se résout par élimination de Gauss-Jordan, en
résolvant chaque variable avec le lemme puis en la substituant partout.
"""

from typing import Dict, Hashable, Iterable, List, Mapping, Tuple

from .regex import EMPTY, Empty, Regex, concat, star, union

Variable = Hashable


def arden_lemma(a: Regex, b: Regex) -> Regex:
    """Plus petite solution de l'équation ``X = a·X ∪ b`` (n°57).

    Returns
    -------
    Regex
        ``a*·b``, normalisée. C'est l'unique solution si ε ∉ L(a) ; si
        ε ∈ L(a), toute expression de la forme ``a*·b ∪ L`` convient
        et ``a*·b`` est la plus petite.

    Complexity
    ----------
    O(|a| + |b|) opérations de construction.

    References
    ----------
    D. N. Arden, Delayed-logic and finite-state machines, 1961.
    """
    return concat(star(a), b)


def solve_system(
    variables: Iterable[Variable],
    coefficients: Mapping[Tuple[Variable, Variable], Regex],
    constants: Mapping[Variable, Regex],
) -> Dict[Variable, Regex]:
    """Résoudre un système d'équations rationnelles (n°58).

    Le système est ``Xᵢ = ∪ⱼ coefficients[(i, j)]·Xⱼ ∪ constants[i]`` ;
    un coefficient ou une constante absents valent ∅. Les variables sont
    éliminées dans l'ordre donné : l'équation de Xₖ est d'abord résolue
    par le lemme d'Arden, puis Xₖ est substituée dans toutes les autres
    équations.

    Parameters
    ----------
    variables : variables, dans l'ordre d'élimination.
    coefficients : coefficient de Xⱼ dans l'équation de Xᵢ.
    constants : terme constant de l'équation de Xᵢ.

    Returns
    -------
    dict
        Plus petite solution : à chaque variable, une expression sans
        variable.

    Raises
    ------
    ValueError
        Variable répétée, ou clé inconnue dans les coefficients ou les
        constantes.

    Complexity
    ----------
    O(n³) opérations sur des expressions pour n variables.

    References
    ----------
    D. N. Arden, 1961 ; Conway, Regular Algebra and Finite Machines, 1971.
    """
    order: List[Variable] = list(variables)
    if len(set(order)) != len(order):
        raise ValueError("Variable répétée.")
    known = set(order)
    for (i, j) in coefficients:
        if i not in known or j not in known:
            raise ValueError(f"Variable inconnue : {(i, j)!r}")
    for i in constants:
        if i not in known:
            raise ValueError(f"Variable inconnue : {i!r}")
    rows: Dict[Variable, Dict[Variable, Regex]] = {i: {} for i in order}
    for (i, j), expr in coefficients.items():
        rows[i][j] = expr
    rest: Dict[Variable, Regex] = {i: constants.get(i, EMPTY) for i in order}
    for k in order:
        loop = star(rows[k].pop(k, EMPTY))
        rows[k] = {j: concat(loop, e) for j, e in rows[k].items()}
        rest[k] = concat(loop, rest[k])
        for i in order:
            factor = rows[i].pop(k, EMPTY)
            if isinstance(factor, Empty):
                continue
            for j, expr in rows[k].items():
                rows[i][j] = union(rows[i].get(j, EMPTY), concat(factor, expr))
            rest[i] = union(rest[i], concat(factor, rest[k]))
    return rest


__all__ = ["arden_lemma", "solve_system"]
