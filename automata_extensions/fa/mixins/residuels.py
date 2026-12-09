"""Classes de Myhill-Nerode (n°59) et automate résiduel (n°60).

La relation de Nerode d'un langage L identifie deux mots u et v quand
u⁻¹L = v⁻¹L, c'est-à-dire quand aucun suffixe ne les distingue. Elle a
autant de classes que le DFA minimal complet a d'états (Myhill-Nerode).
Chaque classe est représentée par son plus petit mot (plus court d'abord,
puis ordre alphabétique) ; les quotients à gauche forment les états de
l'automate résiduel.

Les mots sont des chaînes dont chaque symbole de l'alphabet est un
caractère.

Référence : Hopcroft, Motwani et Ullman, section 4.4 ; Denis, Lemay et
Terlutte, *Residual finite state automata*, 2002.
"""

from collections import deque
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, Tuple

State = Any
EPSILON_NAME = "ε"


class ResiduelsMixin:
    """Quotients, classes de Nerode et automates résiduels."""

    def _nerode_table(self) -> Tuple[Any, Dict[State, str], List[State]]:
        """DFA minimal complet, plus court mot de chaque état, et les
        états dans l'ordre de découverte (plus court d'abord)."""
        machine = self.minimize()
        symbols = sorted(machine.input_symbols)
        words: Dict[State, str] = {machine.initial_state: ""}
        order = [machine.initial_state]
        queue = deque(order)
        while queue:
            state = queue.popleft()
            for symbol in symbols:
                target = machine.transitions[state][symbol]
                if target not in words:
                    words[target] = words[state] + symbol
                    order.append(target)
                    queue.append(target)
        return machine, words, order

    def nerode_classes(self) -> Mapping[str, Any]:
        """Construire les classes de Myhill-Nerode et leurs quotients (n°59).

        Le DFA minimal complet est exploré en largeur, lettres dans l'ordre
        alphabétique : le premier mot qui atteint un état est le plus petit
        mot (court d'abord) de sa classe. Le quotient d'une classe est
        l'automate de u⁻¹L pour un représentant u (voir ``left_quotient``).

        Returns
        -------
        Mapping
            ``{représentant: DFA du quotient}``, dans l'ordre croissant
            des représentants ; le mot vide représente la classe de ε.

        Complexity
        ----------
        O(|Σ|·|Q|²) pour la minimisation, puis O(|Σ|·n) pour n classes
        et O(n²·|Σ|) pour les quotients.

        References
        ----------
        Hopcroft, Motwani & Ullman, section 4.4.
        """
        machine, words, order = self._nerode_table()
        return MappingProxyType(
            {words[s]: machine.left_quotient(words[s]) for s in order}
        )

    def nerode_index(self) -> int:
        """Indice de la relation de Nerode : nombre de classes (n°59).

        Returns
        -------
        int
            Nombre d'états du DFA minimal complet.

        Complexity
        ----------
        O(|Σ|·|Q|²).
        """
        return len(self._nerode_table()[2])

    def nerode_class(self, word: Iterable[str]) -> str:
        """Représentant de la classe de Nerode d'un mot (n°59).

        Parameters
        ----------
        word : mot sur l'alphabet de l'automate.

        Returns
        -------
        str
            Plus petit mot (court d'abord) équivalent à ``word``.

        Raises
        ------
        ValueError
            Si ``word`` contient un symbole hors de l'alphabet.

        Complexity
        ----------
        O(|Σ|·|Q|² + |word|).
        """
        machine, words, _ = self._nerode_table()
        return words[self._nerode_state(machine, word)]

    @staticmethod
    def _nerode_state(machine: Any, word: Iterable[str]) -> State:
        state = machine.initial_state
        for symbol in word:
            if symbol not in machine.input_symbols:
                raise ValueError(f"Symbole hors de l'alphabet : {symbol!r}")
            state = machine.transitions[state][symbol]
        return state

    def nerode_equivalent(self, u: Iterable[str], v: Iterable[str]) -> bool:
        """Dire si u et v ont le même quotient : u⁻¹L = v⁻¹L (n°59).

        Returns
        -------
        bool

        Raises
        ------
        ValueError
            Si un mot contient un symbole hors de l'alphabet.

        Complexity
        ----------
        O(|Σ|·|Q|² + |u| + |v|).
        """
        machine = self.minimize()
        return self._nerode_state(machine, u) == self._nerode_state(
            machine, v
        )

    def residual_automaton(self):
        """Automate résiduel : un état par quotient à gauche (n°60).

        Les états sont les quotients u⁻¹L, nommés par le plus petit mot u
        qui les atteint (``ε`` pour le mot vide). La transition de u⁻¹L
        par a mène à (ua)⁻¹L, et u⁻¹L est final si ε ∈ u⁻¹L, c'est-à-dire
        si u ∈ L. C'est le DFA minimal complet du langage.

        Returns
        -------
        ExtendedDFA
            DFA complet, minimal, isomorphe à ``minimize()``.

        Complexity
        ----------
        O(|Σ|·|Q|²).

        References
        ----------
        Brzozowski, 1964 ; Hopcroft, Motwani & Ullman, section 4.4.
        """
        from ..dfa import ExtendedDFA

        machine, words, order = self._nerode_table()

        def name(state: State) -> str:
            return words[state] or EPSILON_NAME

        return ExtendedDFA(
            states={name(s) for s in order},
            input_symbols=set(machine.input_symbols),
            transitions={
                name(s): {a: name(t) for a, t in machine.transitions[s].items()}
                for s in order
            },
            initial_state=name(machine.initial_state),
            final_states={name(s) for s in order if s in machine.final_states},
        )

    @staticmethod
    def _covered(machine: Any, state: State, others: Iterable[State]) -> bool:
        """Le langage de ``state`` est-il inclus dans l'union de ceux de
        ``others`` ? Exploration des tuples d'états atteints en lisant le
        même mot ; un mot accepté par ``state`` seul est un contre-exemple.
        """
        start = (state, tuple(others))
        seen, todo = {start}, [start]
        symbols = sorted(machine.input_symbols)
        while todo:
            current, rest = todo.pop()
            if current in machine.final_states and not any(
                r in machine.final_states for r in rest
            ):
                return False
            for symbol in symbols:
                step = (
                    machine.transitions[current][symbol],
                    tuple(machine.transitions[r][symbol] for r in rest),
                )
                if step not in seen:
                    seen.add(step)
                    todo.append(step)
        return True

    def canonical_rfsa(self):
        """Automate résiduel canonique (RFSA), à états premiers (n°60).

        Un quotient est *premier* s'il n'est pas l'union des quotients
        qu'il contient strictement. Les états sont les quotients
        premiers ; p -a-> q quand q ⊆ (la cible de p par a) ; p est
        initial quand p ⊆ L, final quand ε ∈ p. Chaque état q reconnaît
        exactement son quotient, et l'automate est souvent bien plus
        petit que le DFA minimal (3ᵉ lettre avant la fin : 4 états contre
        8). Plusieurs états initiaux sont réunis par un état ``start`` et
        des ε-transitions ; le langage vide est représenté par un état
        unique non final.

        Returns
        -------
        ExtendedNFA
            NFA de même langage dont les états sont nommés comme ceux de
            ``residual_automaton``.

        Complexity
        ----------
        O(n³ · |Σ| · 2^n) au pire pour n quotients (le test de primalité
        explore des tuples d'états) ; rapide en pratique.

        References
        ----------
        F. Denis, A. Lemay & A. Terlutte, Residual finite state
        automata, Fundamenta Informaticae 51, 2002.
        """
        from ..nfa import ExtendedNFA

        machine, words, order = self._nerode_table()

        def included(small: State, big: State) -> bool:
            return self._covered(machine, small, [big])

        primes = []
        for state in order:
            below = [
                t for t in order
                if t != state and included(t, state)
            ]
            if not self._covered(machine, state, below):
                primes.append(state)

        def name(state: State) -> str:
            return words[state] or EPSILON_NAME

        if not primes:  # langage vide
            lone = name(machine.initial_state)
            return ExtendedNFA(
                states={lone},
                input_symbols=set(machine.input_symbols),
                transitions={lone: {}},
                initial_state=lone,
                final_states=set(),
            )
        table: Dict[str, Dict[str, set]] = {name(p): {} for p in primes}
        for p in primes:
            for symbol in sorted(machine.input_symbols):
                target = machine.transitions[p][symbol]
                reached = {name(q) for q in primes if included(q, target)}
                if reached:
                    table[name(p)][symbol] = reached
        starts = [p for p in primes if included(p, machine.initial_state)]
        initial = name(starts[0])
        if len(starts) > 1:
            initial = "start"
            while initial in table:
                initial += "'"
            table[initial] = {"": {name(p) for p in starts}}
        return ExtendedNFA(
            states=set(table),
            input_symbols=set(machine.input_symbols),
            transitions=table,
            initial_state=initial,
            final_states={
                name(p) for p in primes if p in machine.final_states
            },
        )
