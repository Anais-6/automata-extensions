"""Trace, atteignables, prédécesseurs, sous-automate et complétude (n°16-20).

Référence : Hopcroft, Motwani et Ullman, *Introduction to Automata
Theory, Languages, and Computation*.
"""

from typing import Any, FrozenSet, Iterable, Tuple

from automata.fa.gnfa import GNFA

from .analyse import _build_graph, _explore, _reverse

State = Any


class OperationsMixin:
    """Trace d'exécution, voisinage des états, sous-automate, complétude."""

    def _refuse_generalized(self) -> None:
        """Signaler les opérations non définies sur un GNFA."""
        if isinstance(self, GNFA):
            raise NotImplementedError("Opération non définie sur un GNFA.")

    # ------------------------------------------------------------------
    # 16. Trace d'exécution
    # ------------------------------------------------------------------

    def trace(self, word: str) -> Tuple[FrozenSet[State], ...]:
        """Donner la trace d'exécution d'un mot (n°16).

        Parameters
        ----------
        word : mot sur l'alphabet de l'automate (``ValueError`` sinon).

        Returns
        -------
        tuple
            ``len(word) + 1`` ensembles d'états : les états actifs avant la
            lecture, puis après chaque lettre (ε-fermés). Un ensemble vide
            signale un blocage. Pour un GNFA, seuls ses vrais états
            apparaissent (pas ceux des NFA d'étiquettes).

        Complexity
        ----------
        O((n + 1)·(|Q| + |E|)) avec n = |word|.
        """
        unknown = set(word) - set(self.input_symbols)
        if unknown:
            raise ValueError(f"Symboles inconnus : {sorted(unknown)}")
        states = frozenset(self.states)
        return tuple(active & states for active in self._run(word))

    # ------------------------------------------------------------------
    # 17. États atteignables depuis un état
    # ------------------------------------------------------------------

    def reachable_states(self, state: State) -> FrozenSet[State]:
        """Calculer les états atteignables depuis un état donné (n°17).

        Parameters
        ----------
        state : état de départ, inclus dans le résultat.

        Returns
        -------
        frozenset
            États atteignables par un chemin (éventuellement vide).

        Complexity
        ----------
        O(|Q| + |E|)
        """
        self._check_state(state)
        return frozenset(self.bfs(state))

    # ------------------------------------------------------------------
    # 18. Prédécesseurs
    # ------------------------------------------------------------------

    def predecessors(self, state: State) -> FrozenSet[State]:
        """Calculer les prédécesseurs directs d'un état (n°18).

        Les ε-transitions sont prises en compte.

        Parameters
        ----------
        state : état de l'automate (``ValueError`` s'il est inconnu).

        Returns
        -------
        frozenset
            États ayant une transition vers ``state``.

        Complexity
        ----------
        O(|E|)
        """
        self._check_state(state)
        return frozenset(
            source for source, _, target in self._edges() if target == state
        )

    def ancestors(self, state: State) -> FrozenSet[State]:
        """Calculer tous les prédécesseurs, directs ou non (n°18).

        Parcours du graphe inversé. ``state`` n'est inclus que s'il se
        trouve sur un cycle.

        Parameters
        ----------
        state : état de l'automate (``ValueError`` s'il est inconnu).

        Returns
        -------
        frozenset
            États depuis lesquels ``state`` est atteignable en au moins une
            transition.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        self._check_state(state)
        graph = _build_graph(_reverse(self._edges()))
        return _explore(graph, graph.get(state, []))

    # ------------------------------------------------------------------
    # 19. Sous-automate induit
    # ------------------------------------------------------------------

    def subautomaton(self, states: Iterable[State]) -> "OperationsMixin":
        """Extraire le sous-automate induit par des états (n°19).

        Parameters
        ----------
        states : états conservés. Ils doivent appartenir à l'automate et
            contenir l'état initial (et l'état final d'un GNFA).

        Returns
        -------
        OperationsMixin
            Nouvel automate du même type, sans modifier ``self``.

        Complexity
        ----------
        O(|Q| + |E|) pour un DFA ou un NFA, O(|Q|²) pour un GNFA.
        """
        keep = frozenset(states)
        for state in keep:
            self._check_state(state)
        missing = self._required_states() - keep
        if missing:
            raise ValueError(f"États obligatoires absents : {set(missing)}")
        return self._restrict(keep)

    # ------------------------------------------------------------------
    # 20. Test de complétude
    # ------------------------------------------------------------------

    def is_complete(self) -> bool:
        """Tester si chaque état a une transition pour chaque symbole (n°20).

        Les ε-transitions ne comptent pas.

        Returns
        -------
        bool
            True si l'automate (DFA ou NFA) est complet.

        Raises
        ------
        NotImplementedError
            Pour un GNFA.

        Complexity
        ----------
        O(|Q|·|Σ| + |E|)
        """
        self._refuse_generalized()
        defined = {(source, label) for source, label, _ in self._edges()}
        return all(
            (state, symbol) in defined
            for state in self.states
            for symbol in self.input_symbols
        )
