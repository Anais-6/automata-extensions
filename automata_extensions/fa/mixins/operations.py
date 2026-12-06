"""Exécution, sous-automates, complétion et complément (n°16 à 22).

Référence : Hopcroft, Motwani et Ullman, *Introduction to Automata
Theory, Languages, and Computation*.
"""

from typing import Any, Dict, FrozenSet, Iterable, List, Set, Tuple

from automata.fa.dfa import DFA
from automata.fa.gnfa import GNFA

from .analyse import Stepper

State = Any


def subset_construction(
    automaton: Any, symbols: Iterable[str]
) -> Tuple[FrozenSet[Any], Dict[Any, Dict[str, Any]], Set[Any]]:
    """Déterminiser paresseusement un automate sur un alphabet donné.

    Seuls les ensembles d'états accessibles sont construits. L'ensemble
    vide joue le rôle d'état puits.

    Returns
    -------
    (état initial, table de transitions complète, états finaux)

    Complexity
    ----------
    O(2^n · |Σ| · (n + m)) au pire, pour n états et m arêtes.
    """
    edges, initial, finals = automaton._symbol_view()
    step = Stepper(edges)
    start = step.closure([initial])
    letters = sorted(symbols)
    table: Dict[Any, Dict[str, Any]] = {}
    accepting: Set[Any] = set()
    stack = [start]
    while stack:
        current = stack.pop()
        if current in table:
            continue
        if current & finals:
            accepting.add(current)
        table[current] = {a: step.move(current, a) for a in letters}
        stack.extend(table[current].values())
    return start, table, accepting


class OperationsMixin:
    """Trace, états atteignables, sous-automate, complétion, complément."""

    def trace(self, word: str) -> Tuple[FrozenSet[State], ...]:
        """Donner la trace d'exécution d'un mot (n°16).

        Parameters
        ----------
        word : mot sur l'alphabet de l'automate (``ValueError`` sinon).

        Returns
        -------
        tuple de len(word) + 1 ensembles d'états : les états actifs avant
        la lecture puis après chaque lettre. Un ensemble vide signale un
        blocage.

        Complexity
        ----------
        O((n + 1)·(|Q| + |E|)) avec n = |word|.
        """
        unknown = set(word) - set(self.input_symbols)
        if unknown:
            raise ValueError(f"Symboles inconnus : {sorted(unknown)}")
        states = frozenset(self.states)
        return tuple(active & states for active in self._run(word))

    def reachable_states(self, state: State) -> FrozenSet[State]:
        """Calculer les états atteignables depuis un état (n°17).

        Parameters
        ----------
        state : état de départ, inclus dans le résultat.

        Returns
        -------
        frozenset des états atteignables.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        self._check_state(state)
        return frozenset(self.bfs(state))

    def predecessors(self, state: State) -> FrozenSet[State]:
        """Calculer les prédécesseurs directs d'un état (n°18).

        Parameters
        ----------
        state : état de l'automate.

        Returns
        -------
        frozenset des états ayant une transition vers ``state``.

        Complexity
        ----------
        O(|E|)
        """
        self._check_state(state)
        return frozenset(
            source for source, _, target in self._edges() if target == state
        )

    def subautomaton(self, states: Iterable[State]) -> "OperationsMixin":
        """Extraire le sous-automate induit par des états (n°19).

        Parameters
        ----------
        states : états conservés. Ils doivent contenir l'état initial (et
            l'état final d'un GNFA).

        Returns
        -------
        nouvel automate du même type.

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

    def _refuse_generalized(self) -> None:
        """Signaler les opérations non définies sur un GNFA."""
        if isinstance(self, GNFA):
            raise NotImplementedError("Opération non définie sur un GNFA.")

    def is_complete(self) -> bool:
        """Tester si chaque état a une transition par symbole (n°20).

        Returns
        -------
        True si l'automate (DFA ou NFA) est complet.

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

    def complete(self) -> "OperationsMixin":
        """Compléter l'automate avec un état puits (n°21).

        Aucun puits n'est ajouté si l'automate est déjà complet.

        Returns
        -------
        nouvel automate complet du même type, de même langage.

        Complexity
        ----------
        O(|Q|·|Σ| + |E|)
        """
        if self.is_complete():
            return self._restrict(frozenset(self.states))
        sink = "puits"
        while sink in self.states:
            sink += "'"
        states = set(self.states) | {sink}
        deterministic = isinstance(self, DFA)
        transitions: Dict[State, Dict[str, Any]] = {q: {} for q in states}
        for source, label, target in self._edges():
            if deterministic:
                transitions[source][label] = target
            else:
                transitions[source].setdefault(label, set()).add(target)
        for state in states:
            for symbol in self.input_symbols:
                transitions[state].setdefault(
                    symbol, sink if deterministic else {sink}
                )
        return self.__class__(
            states=states,
            input_symbols=set(self.input_symbols),
            transitions=transitions,
            initial_state=self.initial_state,
            final_states=set(self.final_states),
        )

    def complement(
        self, *, retain_names: bool = True, minify: bool = False
    ) -> "OperationsMixin":
        """Construire le complément du langage (n°22).

        Un DFA est complété puis ses états finaux et non finaux sont
        échangés. Un NFA ou un GNFA est d'abord déterminisé. La signature
        reste compatible avec ``DFA.complement`` d'automata-lib.

        Parameters
        ----------
        retain_names : conserver les noms d'états lors d'une minimisation.
        minify : minimiser le résultat avec ``DFA.minify``.

        Returns
        -------
        nouveau DFA complet reconnaissant Σ* privé du langage.

        Complexity
        ----------
        O(|Q|·|Σ| + |E|) pour un DFA, exponentielle sinon (hors
        minimisation).
        """
        if isinstance(self, DFA):
            full = self.complete()
            result = full.__class__(
                states=set(full.states),
                input_symbols=set(full.input_symbols),
                transitions={q: dict(r) for q, r in full.transitions.items()},
                initial_state=full.initial_state,
                final_states=set(full.states) - set(full.final_states),
            )
        else:
            from ..dfa import ExtendedDFA  # import local : évite un cycle

            start, table, accepting = subset_construction(
                self, self.input_symbols
            )
            result = ExtendedDFA(
                states=set(table),
                input_symbols=set(self.input_symbols),
                transitions=table,
                initial_state=start,
                final_states=set(table) - accepting,
            )
        return result.minify(retain_names=retain_names) if minify else result
