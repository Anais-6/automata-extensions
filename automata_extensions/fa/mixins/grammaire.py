"""Conversion d'un automate en grammaire régulière (n°55).

La conversion inverse (grammaire -> automate) est
``RegularGrammar.to_nfa``.

Référence : Hopcroft, Motwani et Ullman, *Introduction to Automata
Theory, Languages, and Computation*, section 3.3.
"""

from typing import Any, Dict, List, Tuple

State = Any


class GrammaireMixin:
    """Automate -> grammaire linéaire à droite ou à gauche."""

    def to_right_grammar(self):
        """Associer une grammaire linéaire à droite à l'automate (n°55).

        Chaque état q devient une variable Xq, l'état initial l'axiome ;
        chaque transition q -a-> r donne ``Xq → a Xr`` (``Xq → Xr`` pour
        une ε-transition) et chaque état final f donne ``Xf → ε``. Un
        GNFA est d'abord vu comme un ε-NFA.

        Returns
        -------
        RegularGrammar
            Grammaire du même langage ; ses variables ont le nom des
            états (complété par des ``'`` en cas de collision avec un
            terminal).

        Complexity
        ----------
        O(|Q| + |E|).

        References
        ----------
        Hopcroft, Motwani & Ullman, section 3.3.
        """
        from ...grammar import RegularGrammar

        edges, initial, finals = self._symbol_view()
        terminals = frozenset(self.input_symbols)
        states = set(self.states) | {initial} | set(finals)
        for source, _, target in edges:
            states |= {source, target}
        names = _names(states, terminals)
        rules: List[Tuple[str, Tuple[str, ...]]] = []
        for source, label, target in edges:
            tail = (names[target],)
            rules.append(
                (names[source], tail if label == "" else (label,) + tail)
            )
        rules.extend((names[f], ()) for f in finals)
        return RegularGrammar(
            set(names.values()), terminals, rules, names[initial]
        )

    def to_left_grammar(self):
        """Associer une grammaire linéaire à gauche à l'automate (n°55).

        Xq désigne les mots qui mènent de l'état initial à q : chaque
        transition q -a-> r donne ``Xr → Xq a`` (``Xr → Xq`` pour une
        ε-transition), l'état initial donne ``Xi → ε``, et un nouvel
        axiome S reçoit ``S → Xf`` pour chaque état final f.

        Returns
        -------
        RegularGrammar
            Grammaire du même langage ; si l'automate a des transitions
            elle n'est pas linéaire à droite.

        Complexity
        ----------
        O(|Q| + |E|).

        References
        ----------
        Hopcroft, Motwani & Ullman, section 3.3.
        """
        from ...grammar import RegularGrammar

        edges, initial, finals = self._symbol_view()
        terminals = frozenset(self.input_symbols)
        states = set(self.states) | {initial} | set(finals)
        for source, _, target in edges:
            states |= {source, target}
        names = _names(states, terminals)
        axiom = "S"
        while axiom in terminals | set(names.values()):
            axiom += "'"
        rules: List[Tuple[str, Tuple[str, ...]]] = [(names[initial], ())]
        for source, label, target in edges:
            head = (names[source],)
            rules.append(
                (names[target], head if label == "" else head + (label,))
            )
        rules.extend((axiom, (names[f],)) for f in finals)
        return RegularGrammar(
            set(names.values()) | {axiom}, terminals, rules, axiom
        )

    def to_grammar(self):
        """Synonyme de ``to_right_grammar``."""
        return self.to_right_grammar()


def _names(states: set, terminals: frozenset) -> Dict[State, str]:
    """Nom de variable distinct pour chaque état et pour chaque terminal."""
    used = set(terminals)
    names: Dict[State, str] = {}
    for state in sorted(states, key=repr):
        name = str(state) or "_"
        while name in used:
            name += "'"
        used.add(name)
        names[state] = name
    return names
