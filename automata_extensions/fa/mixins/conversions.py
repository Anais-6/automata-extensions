"""Conversions entre DFA, NFA et GNFA : ``to_dfa``, ``to_nfa``, ``to_gnfa``.

Chaque méthode renvoie un automate étendu équivalent (même langage) du
type demandé et ne modifie jamais l'automate de départ.

Référence : Hopcroft, Motwani et Ullman, *Introduction to Automata
Theory, Languages, and Computation*, chapitres 2 et 3.
"""

from typing import Any, Dict, Set

State = Any


class ConversionMixin:
    """Passage d'un type d'automate à un autre."""

    def to_dfa(self):
        """Automate déterministe équivalent.

        Un DFA est copié tel quel (il peut rester partiel). Un NFA ou un
        GNFA passe par la construction par sous-ensembles
        (``determinize``) et donne un DFA complet.

        Returns
        -------
        ExtendedDFA

        Complexity
        ----------
        O(|Q|) pour un DFA ; O(2^|Q| · |Σ|) sinon.

        References
        ----------
        Hopcroft, Motwani & Ullman, section 2.3.5.
        """
        from ..dfa import ExtendedDFA

        if isinstance(self, ExtendedDFA):
            return self.copy()
        return self.determinize()

    def to_nfa(self):
        """Automate non déterministe équivalent (ε-transitions permises).

        Un DFA devient un NFA aux ensembles d'arrivée à un élément. Un
        GNFA est ramené à un ε-NFA : chaque étiquette régulière est
        remplacée par un petit NFA relié par des ε-transitions, ce qui
        ajoute des états. Un NFA est copié.

        Returns
        -------
        ExtendedNFA

        Complexity
        ----------
        O(|Q| + |E|) pour un DFA ou un NFA ; la taille des étiquettes
        s'ajoute pour un GNFA.

        References
        ----------
        Hopcroft, Motwani & Ullman, section 3.2.3.
        """
        from ..nfa import ExtendedNFA

        edges, initial, finals = self._symbol_view()
        states: Set[State] = set(self.states) | {initial} | set(finals)
        for source, _, target in edges:
            states.add(source)
            states.add(target)
        table: Dict[State, Dict[str, Set[State]]] = {q: {} for q in states}
        for source, label, target in edges:
            table[source].setdefault(label, set()).add(target)
        return ExtendedNFA(
            states=states,
            input_symbols=set(self.input_symbols),
            transitions=table,
            initial_state=initial,
            final_states=set(finals),
        )

    def to_gnfa(self):
        """GNFA normalisé équivalent.

        Un DFA ou un NFA reçoit un nouvel état initial et un nouvel état
        final unique (reliés par ε aux anciens), et ses étiquettes
        deviennent des expressions régulières. Un GNFA est déjà normalisé
        et renvoyé tel quel.

        Returns
        -------
        ExtendedGNFA

        Raises
        ------
        ValueError
            Si un symbole de l'alphabet est réservé aux expressions
            (voir ``eliminate_states``).

        Complexity
        ----------
        O(|Q|² + |E|).

        References
        ----------
        Hopcroft, Motwani & Ullman, section 3.2.1.
        """
        return self.eliminate_states([])
