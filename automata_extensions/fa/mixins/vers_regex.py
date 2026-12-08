"""Conversion d'un automate en expression rationnelle (n°53 et n°54).

Deux méthodes : suppression successive des états (n°53, appuyée sur
``eliminate_states``) et résolution du système d'équations de l'automate
par le lemme d'Arden (n°54).

Référence : Hopcroft, Motwani et Ullman, *Introduction to Automata
Theory, Languages, and Computation*.
"""

from typing import Any, Dict, Iterable, List, Optional

from ...arden import EquationSystem
from ...regex import EMPTY, Regex, parse

State = Any


class VersRegexMixin:
    """Automate -> expression rationnelle."""

    def to_regex_elimination(
        self, order: Optional[Iterable[State]] = None
    ) -> Regex:
        """Calculer l'expression du langage par élimination d'états (n°53).

        L'automate est normalisé (nouvel état initial et nouvel état final
        reliés par ε), puis les états intermédiaires sont supprimés un à
        un avec ``eliminate_states`` : l'arête p -> q devient
        ``R(p,q) | R(p,s) R(s,s)* R(s,q)``. L'étiquette qui reste entre
        l'état initial et l'état final est l'expression cherchée.

        Parameters
        ----------
        order : états à éliminer en premier, dans cet ordre ; les autres
            sont ensuite éliminés par coût croissant. Par défaut, tous
            par coût croissant. L'ordre change la forme de l'expression,
            pas son langage.

        Returns
        -------
        Regex
            Expression normalisée ; ``EMPTY`` si le langage est vide.

        Raises
        ------
        ValueError
            Symbole de l'alphabet réservé à la syntaxe des expressions
            (ou ``ε``, ``∅``), état inconnu ou répété dans ``order``.

        Complexity
        ----------
        O(|Q|³) opérations sur des expressions.

        References
        ----------
        Hopcroft, Motwani & Ullman, section sur la conversion d'un
        automate en expression régulière.
        """
        reserved = sorted(set(self.input_symbols) & {"ε", "∅"})
        if reserved:
            raise ValueError(f"Symboles ambigus pour une expression : {reserved}")
        states, _, initial, final = self._normalized()
        given: List[State] = [] if order is None else list(order)
        others = [
            q for q in states if q not in (initial, final) and q not in given
        ]
        gnfa = self.eliminate_states(given + others if given else None)
        label = gnfa.transitions[initial].get(final)
        return EMPTY if label is None else parse(label).simplify()

    def to_regex_arden(
        self, order: Optional[Iterable[State]] = None
    ) -> Regex:
        """Calculer l'expression du langage par équations d'Arden (n°54).

        À chaque état q on associe l'inconnue Xq, le langage reconnu
        depuis q : ``Xq = ∪ a·Xr`` (pour chaque transition q -a-> r)
        ``∪ ε`` (si q est final). Les ε-transitions donnent le coefficient
        ε. Le système, restreint aux états accessibles, est résolu par
        ``EquationSystem.solve`` (lemme d'Arden) et l'on renvoie la solution de
        l'état initial.

        Parameters
        ----------
        order : états à éliminer en premier ; les autres suivent dans un
            ordre fixe. L'ordre change la forme de l'expression, pas son
            langage.

        Returns
        -------
        Regex
            Expression normalisée ; ``EMPTY`` si le langage est vide.

        Raises
        ------
        ValueError
            État inconnu ou répété dans ``order``.

        Complexity
        ----------
        O(|Q|³) opérations sur des expressions.

        References
        ----------
        D. N. Arden, Delayed-logic and finite-state machines, 1961.
        """
        edges, initial, _ = self._symbol_view()
        system = EquationSystem.from_automaton(
            self, order=order, reachable_only=True
        )
        return system.solve()[initial]

    def to_equation_system(
        self, order: Optional[Iterable[State]] = None
    ) -> EquationSystem:
        """Système d'équations rationnelles de l'automate (n°58).

        Voir ``EquationSystem.from_automaton`` : une inconnue par état,
        qui désigne le langage reconnu depuis cet état.

        Returns
        -------
        EquationSystem

        Raises
        ------
        ValueError
            État inconnu ou répété dans ``order``.

        Complexity
        ----------
        O(|Q| + |E|).
        """
        return EquationSystem.from_automaton(self, order=order)

    def solve_equations(
        self, order: Optional[Iterable[State]] = None
    ) -> Dict[State, Regex]:
        """Résoudre le système de l'automate (n°58).

        Returns
        -------
        dict
            Pour chaque état q, une expression du langage reconnu en
            partant de q.

        Raises
        ------
        ValueError
            État inconnu ou répété dans ``order``.

        Complexity
        ----------
        O(|Q|³) opérations sur des expressions.

        References
        ----------
        D. N. Arden, 1961.
        """
        return self.to_equation_system(order).solve()

    def to_regex(self, method: str = "elimination") -> Regex:
        """Calculer l'expression du langage (n°53 ou n°54).

        Parameters
        ----------
        method : ``"elimination"`` (suppression d'états) ou ``"arden"``
            (système d'équations).

        Returns
        -------
        Regex
            Expression normalisée du langage de l'automate.

        Raises
        ------
        ValueError
            Méthode inconnue.

        Complexity
        ----------
        O(|Q|³) opérations sur des expressions.
        """
        if method == "elimination":
            return self.to_regex_elimination()
        if method == "arden":
            return self.to_regex_arden()
        raise ValueError(f"Méthode inconnue : {method!r}")
