"""Lemme d'Arden et systèmes d'équations rationnelles.

Une équation rationnelle a la forme ``X = A·X ∪ B`` où A et B sont des
expressions rationnelles. Le lemme d'Arden en donne la plus petite
solution : ``X = A*·B`` (la seule si ε ∉ L(A)). Un système
``Xᵢ = Σⱼ Aᵢⱼ·Xⱼ ∪ Bᵢ`` se résout par élimination de Gauss-Jordan, en
résolvant chaque variable avec le lemme puis en la substituant partout.
"""

from dataclasses import dataclass
from typing import Any, Dict, Hashable, Iterable, List, Mapping, Optional, Tuple

from .regex import EMPTY, EPSILON, Empty, Regex, Symbol, concat, star, union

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


def has_unique_solution(a: Regex) -> bool:
    """Dire si ``X = a·X ∪ b`` a une solution unique, quel que soit b (n°57).

    Returns
    -------
    bool
        ``True`` exactement quand ε ∉ L(a). Sinon toute union de
        ``a*·b`` et d'un langage quelconque est encore solution.

    Complexity
    ----------
    O(|a|).

    References
    ----------
    D. N. Arden, 1961.
    """
    return not a.nullable()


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


@dataclass(frozen=True)
class EquationSystem:
    """Système d'équations rationnelles ``Xᵢ = ∪ⱼ Aᵢⱼ·Xⱼ ∪ Bᵢ`` (n°58).

    Le système est immuable : ``variables`` donne l'ordre d'élimination,
    ``terms`` les couples ``((i, j), Aᵢⱼ)`` non vides et ``constants`` les
    couples ``(i, Bᵢ)`` non vides.
    """

    variables: Tuple[Variable, ...]
    terms: Tuple[Tuple[Tuple[Variable, Variable], Regex], ...]
    constants: Tuple[Tuple[Variable, Regex], ...]

    @classmethod
    def of(
        cls,
        variables: Iterable[Variable],
        coefficients: Mapping[Tuple[Variable, Variable], Regex],
        constants: Mapping[Variable, Regex],
    ) -> "EquationSystem":
        """Construire un système en validant ses variables.

        Raises
        ------
        ValueError
            Variable répétée ou clé inconnue (comme ``solve_system``).

        Complexity
        ----------
        O(n + |coefficients|).
        """
        order = tuple(variables)
        solve_system(order, {}, {})  # contrôle des répétitions
        known = set(order)
        for (i, j) in coefficients:
            if i not in known or j not in known:
                raise ValueError(f"Variable inconnue : {(i, j)!r}")
        for i in constants:
            if i not in known:
                raise ValueError(f"Variable inconnue : {i!r}")
        terms = tuple(
            ((i, j), coefficients[(i, j)])
            for i in order for j in order
            if (i, j) in coefficients
            and not isinstance(coefficients[(i, j)], Empty)
        )
        consts = tuple(
            (i, constants[i]) for i in order
            if i in constants and not isinstance(constants[i], Empty)
        )
        return cls(order, terms, consts)

    @classmethod
    def from_automaton(
        cls,
        automaton: Any,
        order: Optional[Iterable[Hashable]] = None,
        reachable_only: bool = False,
    ) -> "EquationSystem":
        """Système associé à un automate (n°58).

        L'inconnue Xq est le langage reconnu depuis l'état q :
        ``Xq = ∪ a·Xr`` (pour chaque transition q -a-> r, ε pour une
        ε-transition) ``∪ ε`` (si q est final). Un GNFA est vu comme un
        ε-NFA.

        Parameters
        ----------
        automaton : DFA, NFA ou GNFA étendu.
        order : états à placer en tête de l'ordre d'élimination ; les
            autres suivent triés par ``repr``.
        reachable_only : ne garder que les états accessibles depuis
            l'état initial.

        Returns
        -------
        EquationSystem

        Raises
        ------
        ValueError
            État inconnu ou répété dans ``order``.

        Complexity
        ----------
        O(|Q| + |E|) opérations de construction.

        References
        ----------
        Hopcroft, Motwani & Ullman ; Conway, Regular Algebra and Finite
        Machines, 1971.
        """
        edges, initial, finals = automaton._symbol_view()
        states = set(automaton.states) | {initial} | set(finals)
        for source, _, target in edges:
            states |= {source, target}
        if reachable_only:
            successors: Dict[Hashable, List[Hashable]] = {}
            for source, _, target in edges:
                successors.setdefault(source, []).append(target)
            states, todo = {initial}, [initial]
            while todo:
                for target in successors.get(todo.pop(), ()):
                    if target not in states:
                        states.add(target)
                        todo.append(target)
        given = [] if order is None else list(order)
        if len(set(given)) != len(given):
            raise ValueError("Variable répétée.")
        for state in given:
            if state not in states and state not in automaton.states:
                raise ValueError(f"État inconnu : {state!r}")
        ranked = [q for q in given if q in states]
        variables = ranked + [
            q for q in sorted(states, key=repr) if q not in ranked
        ]
        coefficients: Dict[Tuple[Hashable, Hashable], Regex] = {}
        for source, label, target in edges:
            if source in states:
                piece = EPSILON if label == "" else Symbol(label)
                key = (source, target)
                coefficients[key] = union(coefficients.get(key, EMPTY), piece)
        constants = {q: EPSILON for q in finals if q in states}
        return cls.of(variables, coefficients, constants)

    def coefficient(self, i: Variable, j: Variable) -> Regex:
        """Coefficient de Xⱼ dans l'équation de Xᵢ (∅ s'il est absent).

        Returns
        -------
        Regex

        Complexity
        ----------
        O(|terms|).
        """
        return dict(self.terms).get((i, j), EMPTY)

    def constant(self, i: Variable) -> Regex:
        """Terme constant de l'équation de Xᵢ (∅ s'il est absent).

        Returns
        -------
        Regex

        Complexity
        ----------
        O(|constants|).
        """
        return dict(self.constants).get(i, EMPTY)

    def solve(
        self, order: Optional[Iterable[Variable]] = None
    ) -> Dict[Variable, Regex]:
        """Résoudre le système par le lemme d'Arden (n°58).

        Parameters
        ----------
        order : variables à éliminer en premier ; les autres suivent
            dans l'ordre du système. L'ordre change la forme des
            solutions, pas leur langage.

        Returns
        -------
        dict
            Plus petite solution, une expression par variable.

        Raises
        ------
        ValueError
            Variable inconnue ou répétée dans ``order``.

        Complexity
        ----------
        O(n³) opérations sur des expressions.

        References
        ----------
        D. N. Arden, 1961 ; Conway, 1971.
        """
        given = [] if order is None else list(order)
        known = set(self.variables)
        if len(set(given)) != len(given) or not set(given) <= known:
            raise ValueError("Ordre d'élimination invalide.")
        sequence = given + [v for v in self.variables if v not in given]
        return solve_system(sequence, dict(self.terms), dict(self.constants))

    def to_text(self) -> str:
        """Écrire le système, une équation par ligne.

        Returns
        -------
        str
            Par exemple ``0 = a 1 | ε`` ; ``∅`` pour une équation sans
            terme.

        Complexity
        ----------
        O(|terms| + |constants|).
        """
        lines = []
        for i in self.variables:
            parts = []
            for j in self.variables:
                coefficient = self.coefficient(i, j)
                if isinstance(coefficient, Empty):
                    continue
                if coefficient == EPSILON:
                    parts.append(str(j))
                elif "|" in str(coefficient):
                    parts.append(f"({coefficient}) {j}")
                else:
                    parts.append(f"{coefficient} {j}")
            if not isinstance(self.constant(i), Empty):
                parts.append(str(self.constant(i)))
            lines.append(f"{i} = " + (" | ".join(parts) if parts else "∅"))
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_text()


__all__ = [
    "EquationSystem",
    "arden_lemma",
    "has_unique_solution",
    "solve_system",
]
