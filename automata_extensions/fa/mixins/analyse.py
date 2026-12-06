"""Algorithmes d'analyse communs aux DFA, NFA et GNFA (n°1 à 15).

Tous les automates sont vus comme un graphe orienté dont les arêtes sont
des triplets ``(source, étiquette, destination)``. Seule la méthode
``_edges`` dépend du type d'automate.

Notations des complexités : |Q| états et |E| arêtes. Les parcours trient
les voisins pour produire un ordre reproductible, ce qui ajoute au pire un
facteur O(log |E|), omis dans les formules.

Référence : Hopcroft, Motwani et Ullman, *Introduction to Automata
Theory, Languages, and Computation*.
"""

from collections import deque
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from automata.fa.dfa import DFA
from automata.fa.gnfa import GNFA
from automata.fa.nfa import NFA

State = Any
Edge = Tuple[State, str, State]
Graph = Dict[State, List[State]]

EPSILON = ""


def _build_graph(edges: Iterable[Edge]) -> Graph:
    """Construire la liste d'adjacence d'un ensemble d'arêtes."""
    graph: Graph = {}
    for source, _, target in sorted(edges, key=repr):
        graph.setdefault(source, []).append(target)
    return graph


def _reverse(edges: Iterable[Edge]) -> List[Edge]:
    """Inverser le sens de toutes les arêtes."""
    return [(target, label, source) for source, label, target in edges]


def _explore(graph: Graph, sources: Iterable[State]) -> FrozenSet[State]:
    """Retourner les sommets atteignables depuis les sources, en O(|Q|+|E|)."""
    visited: Set[State] = set()
    stack = list(sources)
    while stack:
        state = stack.pop()
        if state not in visited:
            visited.add(state)
            stack.extend(graph.get(state, []))
    return frozenset(visited)


def _useful(
    edges: List[Edge], initial: State, finals: Iterable[State]
) -> FrozenSet[State]:
    """Retourner les états à la fois accessibles et coaccessibles."""
    accessible = _explore(_build_graph(edges), [initial])
    coaccessible = _explore(_build_graph(_reverse(edges)), finals)
    return accessible & coaccessible


def _tarjan(
    states: Iterable[State], graph: Graph
) -> FrozenSet[FrozenSet[State]]:
    """Algorithme de Tarjan, en O(|Q|+|E|)."""
    index: Dict[State, int] = {}
    low: Dict[State, int] = {}
    stack: List[State] = []
    on_stack: Set[State] = set()
    components: List[FrozenSet[State]] = []

    def visit(state: State) -> None:
        index[state] = low[state] = len(index)
        stack.append(state)
        on_stack.add(state)
        for target in graph.get(state, []):
            if target not in index:
                visit(target)
                low[state] = min(low[state], low[target])
            elif target in on_stack:
                low[state] = min(low[state], index[target])
        if low[state] == index[state]:
            component: Set[State] = set()
            while state not in component:
                member = stack.pop()
                on_stack.remove(member)
                component.add(member)
            components.append(frozenset(component))

    for state in sorted(states, key=repr):
        if state not in index:
            visit(state)
    return frozenset(components)


def _has_back_edge(sources: Iterable[State], graph: Graph) -> bool:
    """Chercher une arête de retour par DFS, en O(|Q|+|E|)."""
    active: Set[State] = set()
    done: Set[State] = set()

    def visit(state: State) -> bool:
        active.add(state)
        for target in graph.get(state, []):
            if target in active:
                return True
            if target not in done and visit(target):
                return True
        active.remove(state)
        done.add(state)
        return False

    return any(state not in done and visit(state) for state in sources)


def _regex_nfa_edges(nfa: NFA) -> List[Edge]:
    """Lister les arêtes d'un NFA construit à partir d'une étiquette."""
    return [
        (source, label, target)
        for source, row in nfa.transitions.items()
        for label, targets in row.items()
        for target in targets
    ]


class Stepper:
    """Déplacements dans un ε-NFA décrit par ses arêtes."""

    def __init__(self, edges: List[Edge]) -> None:
        self._epsilon = _build_graph(e for e in edges if e[1] == EPSILON)
        self._moves: Dict[Tuple[State, str], Set[State]] = {}
        for source, label, target in edges:
            if label != EPSILON:
                self._moves.setdefault((source, label), set()).add(target)

    def closure(self, states: Iterable[State]) -> FrozenSet[State]:
        """Ajouter les états atteignables par ε-transitions."""
        return _explore(self._epsilon, states)

    def move(self, states: Iterable[State], symbol: str) -> FrozenSet[State]:
        """Lire une lettre depuis un ensemble d'états."""
        targets: Set[State] = set()
        for state in states:
            targets |= self._moves.get((state, symbol), set())
        return self.closure(targets)


class AnalyseMixin:
    """Parcours, accessibilité, émondage, cycles et décisions."""

    # ------------------------------------------------------------------
    # Méthodes internes
    # ------------------------------------------------------------------

    def _edges(self) -> List[Edge]:
        """Retourner les arêtes de l'automate, quel que soit son type."""
        if isinstance(self, GNFA):  # à tester avant NFA : GNFA en hérite
            return [
                (source, label, target)
                for source, row in self.transitions.items()
                for target, label in row.items()
                if label is not None
            ]
        if isinstance(self, DFA):
            return [
                (source, label, target)
                for source, row in self.transitions.items()
                for label, target in row.items()
            ]
        return _regex_nfa_edges(self)

    def _finals(self) -> FrozenSet[State]:
        """Retourner les états finaux (un seul pour un GNFA)."""
        if isinstance(self, GNFA):
            return frozenset({self.final_state})
        return frozenset(self.final_states)

    def _check_state(self, state: State) -> None:
        """Lever ``ValueError`` si l'état n'appartient pas à l'automate."""
        if state not in self.states:
            raise ValueError(f"État inconnu : {state!r}")

    def _start(self, start: Optional[State]) -> State:
        """Retourner l'état de départ d'un parcours (initial par défaut)."""
        if start is None:
            return self.initial_state
        self._check_state(start)
        return start

    # ------------------------------------------------------------------
    # 1 et 2. Parcours
    # ------------------------------------------------------------------

    def dfs(self, start: Optional[State] = None) -> Tuple[State, ...]:
        """Parcours en profondeur itératif, à l'aide d'une pile (n°1).

        Parameters
        ----------
        start : état de départ (état initial par défaut).

        Returns
        -------
        tuple des états atteints, dans l'ordre de visite.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        graph = _build_graph(self._edges())
        order: List[State] = []
        visited: Set[State] = set()
        stack = [self._start(start)]
        while stack:
            state = stack.pop()
            if state not in visited:
                visited.add(state)
                order.append(state)
                stack.extend(reversed(graph.get(state, [])))
        return tuple(order)

    def dfs_recursive(
        self, start: Optional[State] = None
    ) -> Tuple[State, ...]:
        """Parcours en profondeur récursif (n°1).

        La profondeur est limitée par la pile de récursion de Python.

        Parameters
        ----------
        start : état de départ (état initial par défaut).

        Returns
        -------
        tuple des états atteints, dans l'ordre de visite.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        graph = _build_graph(self._edges())
        order: List[State] = []
        visited: Set[State] = set()

        def visit(state: State) -> None:
            visited.add(state)
            order.append(state)
            for target in graph.get(state, []):
                if target not in visited:
                    visit(target)

        visit(self._start(start))
        return tuple(order)

    def bfs(self, start: Optional[State] = None) -> Tuple[State, ...]:
        """Parcours en largeur, par niveaux, à l'aide d'une file (n°2).

        Parameters
        ----------
        start : état de départ (état initial par défaut).

        Returns
        -------
        tuple des états atteints, dans l'ordre de visite.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        graph = _build_graph(self._edges())
        first = self._start(start)
        order: List[State] = []
        visited: Set[State] = {first}
        queue = deque([first])
        while queue:
            state = queue.popleft()
            order.append(state)
            for target in graph.get(state, []):
                if target not in visited:
                    visited.add(target)
                    queue.append(target)
        return tuple(order)

    # ------------------------------------------------------------------
    # 3 à 7. Accessibilité
    # ------------------------------------------------------------------

    def accessible_states(self) -> FrozenSet[State]:
        """Calculer les états accessibles depuis l'état initial (n°3).

        Returns
        -------
        frozenset des états accessibles.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        return frozenset(self.bfs())

    def is_accessible(self, state: State) -> bool:
        """Tester si un état est accessible (n°4).

        Parameters
        ----------
        state : état de l'automate (``ValueError`` s'il est inconnu).

        Returns
        -------
        True si l'état est accessible.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        self._check_state(state)
        return state in self.accessible_states()

    def coaccessible_states(self) -> FrozenSet[State]:
        """Calculer les états coaccessibles (n°5).

        On parcourt le graphe renversé depuis les états finaux.

        Returns
        -------
        frozenset des états depuis lesquels un état final est atteignable.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        return _explore(_build_graph(_reverse(self._edges())), self._finals())

    def is_coaccessible(self, state: State) -> bool:
        """Tester si un état est coaccessible (n°6).

        Parameters
        ----------
        state : état de l'automate (``ValueError`` s'il est inconnu).

        Returns
        -------
        True si l'état est coaccessible.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        self._check_state(state)
        return state in self.coaccessible_states()

    def useful_states(self) -> FrozenSet[State]:
        """Calculer les états utiles (n°7).

        Returns
        -------
        frozenset des états accessibles et coaccessibles.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        return self.accessible_states() & self.coaccessible_states()

    # ------------------------------------------------------------------
    # 8 et 9. Émondage
    # ------------------------------------------------------------------

    def _required_states(self) -> FrozenSet[State]:
        """États que le constructeur exige même s'ils sont inutiles."""
        if isinstance(self, GNFA):
            return frozenset({self.initial_state, self.final_state})
        return frozenset({self.initial_state})

    def trim(self) -> "AnalyseMixin":
        """Émonder l'automate sans modifier ``self`` (n°8).

        Si le langage est vide, on conserve seulement l'état initial (et
        l'état final d'un GNFA), obligatoires pour construire un automate.

        Returns
        -------
        nouvel automate du même type, reconnaissant le même langage.

        Complexity
        ----------
        O(|Q| + |E|) pour un DFA ou un NFA, O(|Q|²) pour un GNFA.
        """
        useful = self.useful_states()
        return self._restrict(useful if useful else self._required_states())

    def _restrict(self, keep: FrozenSet[State]) -> "AnalyseMixin":
        """Construire le sous-automate induit par ``keep``."""
        if isinstance(self, GNFA):
            return self.__class__(
                states=set(keep),
                input_symbols=set(self.input_symbols),
                transitions={
                    source: {
                        target: label
                        for target, label in self.transitions[source].items()
                        if target in keep
                    }
                    for source in keep
                    if source != self.final_state
                },
                initial_state=self.initial_state,
                final_state=self.final_state,
            )

        transitions: Dict[State, Dict[str, Any]] = {q: {} for q in keep}
        for source, label, target in self._edges():
            if source in keep and target in keep:
                if isinstance(self, DFA):
                    transitions[source][label] = target
                else:
                    transitions[source].setdefault(label, set()).add(target)

        options: Dict[str, Any] = {}
        if isinstance(self, DFA):
            options["allow_partial"] = True
        return self.__class__(
            states=set(keep),
            input_symbols=set(self.input_symbols),
            transitions=transitions,
            initial_state=self.initial_state,
            final_states=set(self._finals() & keep),
            **options,
        )

    def is_trim(self) -> bool:
        """Tester si l'automate est émondé (n°9).

        Cas particulier : pour un langage vide, l'automate réduit à ses
        états obligatoires, sans transition, est considéré comme émondé.

        Returns
        -------
        True si tous les états sont utiles.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        useful = self.useful_states()
        if useful:
            return useful == frozenset(self.states)
        return (
            frozenset(self.states) == self._required_states()
            and not self._edges()
        )

    # ------------------------------------------------------------------
    # 10 à 12. Composantes et cycles
    # ------------------------------------------------------------------

    def strongly_connected_components(self) -> FrozenSet[FrozenSet[State]]:
        """Calculer les composantes fortement connexes par Tarjan (n°10).

        Returns
        -------
        frozenset des composantes, chacune étant un frozenset d'états.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        return _tarjan(self.states, _build_graph(self._edges()))

    def has_cycle(self) -> bool:
        """Détecter un cycle, boucles et ε-cycles compris (n°11).

        Returns
        -------
        True si un parcours en profondeur trouve une arête de retour.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        return _has_back_edge(self.states, _build_graph(self._edges()))

    def has_cycle_from(self, state: State) -> bool:
        """Détecter un cycle atteignable depuis un état (n°12).

        Parameters
        ----------
        state : état de départ (``ValueError`` s'il est inconnu).

        Returns
        -------
        True si le sous-graphe accessible depuis ``state`` a un cycle.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        self._check_state(state)
        return _has_back_edge([state], _build_graph(self._edges()))

    # ------------------------------------------------------------------
    # 13 et 14. Langage vide, fini ou infini
    # ------------------------------------------------------------------

    def is_empty(self) -> bool:
        """Décider si le langage reconnu est vide (n°13).

        Returns
        -------
        True si aucun état accessible n'est final.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        return not (self.accessible_states() & self._finals())

    def is_infinite(self) -> bool:
        """Décider si le langage reconnu est infini (n°14).

        Il faut un cycle entre états utiles qui lise au moins une lettre :
        un cycle formé uniquement d'ε-transitions ne suffit pas. Pour un
        GNFA, une étiquette utile de langage infini (``a*``) suffit aussi.

        Returns
        -------
        True si le langage est infini.

        Complexity
        ----------
        O(|Q| + |E|) pour un DFA ou un NFA. Pour un GNFA, on ajoute la
        construction et le parcours d'un NFA par étiquette utile.
        """
        edges = self._edges()
        useful = _useful(edges, self.initial_state, self._finals())
        component = {
            state: number
            for number, members in enumerate(
                self.strongly_connected_components()
            )
            for state in members
        }
        for source, label, target in edges:
            if source not in useful or target not in useful:
                continue
            in_cycle = component[source] == component[target]
            if label == EPSILON:
                continue
            if not isinstance(self, GNFA):
                if in_cycle:
                    return True
                continue
            nfa = NFA.from_regex(label, input_symbols=self.input_symbols)
            inner = _regex_nfa_edges(nfa)
            inner_useful = _useful(inner, nfa.initial_state, nfa.final_states)
            letters = [
                (p, a, q)
                for p, a, q in inner
                if a != EPSILON and p in inner_useful and q in inner_useful
            ]
            if in_cycle and letters:
                return True
            inner_graph = _build_graph(inner)
            if any(p in _explore(inner_graph, [q]) for p, _, q in letters):
                return True
        return False

    def is_finite(self) -> bool:
        """Décider si le langage reconnu est fini (n°14).

        Returns
        -------
        True si le langage n'est pas infini.

        Complexity
        ----------
        Identique à ``is_infinite``.
        """
        return not self.is_infinite()

    # ------------------------------------------------------------------
    # 15. Reconnaissance d'un mot
    # ------------------------------------------------------------------

    def accepts(self, word: str) -> bool:
        """Reconnaître un mot en simulant l'automate (n°15).

        Parameters
        ----------
        word : mot à lire.

        Returns
        -------
        True si le mot appartient au langage.

        Complexity
        ----------
        Avec n = |word| : O((n + 1)·(|Q| + |E|)), où Q et E sont ceux du
        ε-NFA simulé (pour un GNFA, étiquettes développées).
        """
        if any(symbol not in self.input_symbols for symbol in word):
            return False
        _, _, finals = self._symbol_view()
        return bool(self._run(word)[-1] & finals)

    def _symbol_view(self) -> Tuple[List[Edge], State, FrozenSet[State]]:
        """Voir l'automate comme un ε-NFA : (arêtes, initial, finaux).

        Chaque étiquette régulière d'un GNFA est remplacée par un NFA
        équivalent, relié par des ε-transitions.
        """
        if not isinstance(self, GNFA):
            return self._edges(), self.initial_state, self._finals()
        edges: List[Edge] = []
        for number, (source, label, target) in enumerate(
            sorted(self._edges(), key=repr)
        ):
            if label == EPSILON:
                edges.append((source, EPSILON, target))
                continue
            nfa = NFA.from_regex(label, input_symbols=self.input_symbols)

            def rename(state: State, key: int = number) -> State:
                return ("regex", key, state)

            edges.append((source, EPSILON, rename(nfa.initial_state)))
            edges.extend(
                (rename(p), a, rename(q)) for p, a, q in _regex_nfa_edges(nfa)
            )
            edges.extend(
                (rename(f), EPSILON, target) for f in nfa.final_states
            )
        return edges, self.initial_state, self._finals()

    def _run(self, word: str) -> Tuple[FrozenSet[State], ...]:
        """Ensembles d'états actifs avant et après chaque lettre."""
        edges, initial, _ = self._symbol_view()
        step = Stepper(edges)
        history = [step.closure([initial])]
        for symbol in word:
            history.append(step.move(history[-1], symbol))
        return tuple(history)
