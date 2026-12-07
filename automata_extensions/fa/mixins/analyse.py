"""Parcours, accessibilité, émondage, cycles, décisions (n°1 à 15, 33-34).

Tous les automates (DFA, NFA, GNFA) sont vus comme un graphe orienté dont
les arêtes sont des triplets ``(source, étiquette, destination)``. Seule la
méthode ``_edges`` dépend du type d'automate : les algorithmes sont donc
écrits une seule fois, au niveau de ``ExtendedFA``.

Notations : |Q| états et |E| arêtes. Les voisins sont triés pour que les
parcours soient reproductibles (facteur O(log |E|) omis des complexités).
Aucun algorithme n'est récursif, sauf ``dfs_recursive`` (n°1) : ils
supportent donc de très grands automates.

Pour la reconnaissance, la trace et le test d'infinité, un GNFA est ramené
à un ε-NFA : chaque étiquette régulière est remplacée par un NFA construit
avec ``NFA.from_regex`` (méthode ``_symbol_view``).

Référence : Hopcroft, Motwani et Ullman, *Introduction to Automata
Theory, Languages, and Computation* ; Tarjan (1972) pour les composantes.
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
    """Construire la liste d'adjacence (voisins triés) d'arêtes données."""
    graph: Graph = {}
    for source, _, target in sorted(edges, key=repr):
        graph.setdefault(source, []).append(target)
    return graph


def _reverse(edges: Iterable[Edge]) -> List[Edge]:
    """Inverser le sens de toutes les arêtes."""
    return [(target, label, source) for source, label, target in edges]


def _explore(graph: Graph, sources: Iterable[State]) -> FrozenSet[State]:
    """Sommets atteignables depuis les sources, en O(|Q| + |E|)."""
    visited: Set[State] = set()
    stack = list(sources)
    while stack:
        state = stack.pop()
        if state not in visited:
            visited.add(state)
            stack.extend(graph.get(state, []))
    return frozenset(visited)


def _tarjan(
    states: Iterable[State], graph: Graph
) -> FrozenSet[FrozenSet[State]]:
    """Composantes fortement connexes de Tarjan, version itérative."""
    index: Dict[State, int] = {}
    low: Dict[State, int] = {}
    stack: List[State] = []
    on_stack: Set[State] = set()
    components: List[FrozenSet[State]] = []

    for root in sorted(states, key=repr):
        if root in index:
            continue
        index[root] = low[root] = len(index)
        stack.append(root)
        on_stack.add(root)
        work = [(root, iter(graph.get(root, [])))]
        while work:
            state, neighbours = work[-1]
            advanced = False
            for target in neighbours:
                if target not in index:
                    index[target] = low[target] = len(index)
                    stack.append(target)
                    on_stack.add(target)
                    work.append((target, iter(graph.get(target, []))))
                    advanced = True
                    break
                if target in on_stack:
                    low[state] = min(low[state], index[target])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[state])
            if low[state] == index[state]:
                component: Set[State] = set()
                while state not in component:
                    member = stack.pop()
                    on_stack.remove(member)
                    component.add(member)
                components.append(frozenset(component))
    return frozenset(components)


def _has_back_edge(graph: Graph, sources: Iterable[State]) -> bool:
    """Chercher une arête de retour par DFS itératif, en O(|Q| + |E|).

    Un sommet "actif" est sur le chemin courant ; atteindre un sommet actif
    prouve l'existence d'un cycle (les boucles comprises).
    """
    color: Dict[State, int] = {}  # 1 : actif, 2 : terminé
    for root in sources:
        if root in color:
            continue
        color[root] = 1
        work = [(root, iter(graph.get(root, [])))]
        while work:
            state, neighbours = work[-1]
            for target in neighbours:
                status = color.get(target)
                if status == 1:
                    return True
                if status is None:
                    color[target] = 1
                    work.append((target, iter(graph.get(target, []))))
                    break
            else:
                color[state] = 2
                work.pop()
    return False


def _nfa_edges(nfa: NFA) -> List[Edge]:
    """Arêtes d'un NFA de la bibliothèque (étiquette ε : ``""``)."""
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
        """Lire une lettre depuis un ensemble d'états, puis ε-fermer."""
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
        """Arêtes de l'automate, quel que soit son type."""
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
        return [
            (source, label, target)
            for source, row in self.transitions.items()
            for label, targets in row.items()
            for target in targets
        ]

    def _finals(self) -> FrozenSet[State]:
        """États finaux (un seul pour un GNFA)."""
        if isinstance(self, GNFA):
            return frozenset({self.final_state})
        return frozenset(self.final_states)

    def _required_states(self) -> FrozenSet[State]:
        """États que le constructeur exige même s'ils sont inutiles."""
        if isinstance(self, GNFA):
            return frozenset({self.initial_state, self.final_state})
        return frozenset({self.initial_state})

    def _check_state(self, state: State) -> None:
        """Lever ``ValueError`` si l'état n'appartient pas à l'automate."""
        if state not in self.states:
            raise ValueError(f"État inconnu : {state!r}")

    def _start(self, start: Optional[State]) -> State:
        """État de départ d'un parcours (état initial par défaut)."""
        if start is None:
            return self.initial_state
        self._check_state(start)
        return start

    # ------------------------------------------------------------------
    # 1 et 2. Parcours
    # ------------------------------------------------------------------

    def dfs(self, start: Optional[State] = None) -> Tuple[State, ...]:
        """Parcours en profondeur itératif, avec une pile (n°1).

        Parameters
        ----------
        start : état de départ (état initial par défaut).

        Returns
        -------
        tuple
            États atteints, dans l'ordre de visite.

        Complexity
        ----------
        O(|Q| + |E|)

        References
        ----------
        Hopcroft, Motwani & Ullman.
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

        La profondeur est limitée par la pile de récursion de Python
        (environ 1000 états en chaîne) : préférer ``dfs`` pour les grands
        automates.

        Parameters
        ----------
        start : état de départ (état initial par défaut).

        Returns
        -------
        tuple
            États atteints, dans le même ordre que ``dfs``.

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
        """Parcours en largeur, par niveaux, avec une file (n°2).

        Parameters
        ----------
        start : état de départ (état initial par défaut).

        Returns
        -------
        tuple
            États atteints, dans l'ordre de visite.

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
        """États accessibles depuis l'état initial (n°3).

        Returns
        -------
        frozenset
            États atteignables par un chemin depuis l'état initial.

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
        bool
            True si l'état appartient aux états accessibles.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        self._check_state(state)
        return state in self.accessible_states()

    def coaccessible_states(self) -> FrozenSet[State]:
        """États coaccessibles : ceux qui mènent à un état final (n°5).

        On parcourt le graphe renversé depuis les états finaux.

        Returns
        -------
        frozenset
            États depuis lesquels un état final est atteignable.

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
        bool
            True si l'état appartient aux états coaccessibles.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        self._check_state(state)
        return state in self.coaccessible_states()

    def useful_states(self) -> FrozenSet[State]:
        """États utiles : accessibles et coaccessibles (n°7).

        Returns
        -------
        frozenset
            Intersection des états accessibles et coaccessibles.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        return self.accessible_states() & self.coaccessible_states()

    # ------------------------------------------------------------------
    # 8 et 9. Émondage
    # ------------------------------------------------------------------

    def _restrict(
        self, keep: FrozenSet[State], keep_edges: bool = True
    ) -> "AnalyseMixin":
        """Sous-automate induit par ``keep``, sans modifier ``self``."""
        if isinstance(self, GNFA):
            rows = {
                source: {
                    target: label if keep_edges else None
                    for target, label in self.transitions[source].items()
                    if target in keep
                }
                for source in keep
                if source != self.final_state
            }
            return self.__class__(
                states=set(keep),
                input_symbols=set(self.input_symbols),
                transitions=rows,
                initial_state=self.initial_state,
                final_state=self.final_state,
            )

        transitions: Dict[State, Dict[str, Any]] = {q: {} for q in keep}
        for source, label, target in self._edges() if keep_edges else []:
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

    def trim(self) -> "AnalyseMixin":
        """Émonder l'automate sans modifier ``self`` (n°8).

        On ne garde que les états utiles. Si le langage est vide, on garde
        seulement les états obligatoires du constructeur (l'état initial,
        et l'état final d'un GNFA), sans aucune transition.

        Returns
        -------
        AnalyseMixin
            Nouvel automate du même type, de même langage.

        Complexity
        ----------
        O(|Q| + |E|) pour un DFA ou un NFA, O(|Q|²) pour un GNFA.
        """
        useful = self.useful_states()
        if useful:
            return self._restrict(useful)
        return self._restrict(self._required_states(), keep_edges=False)

    def is_trim(self) -> bool:
        """Tester si l'automate est émondé (n°9).

        Pour un langage vide, l'automate réduit à ses états obligatoires,
        sans transition, est considéré comme émondé.

        Returns
        -------
        bool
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
    # 10. Composantes fortement connexes
    # ------------------------------------------------------------------

    def strongly_connected_components(self) -> FrozenSet[FrozenSet[State]]:
        """Composantes fortement connexes, par Tarjan (n°10).

        Returns
        -------
        frozenset
            Les composantes, chacune étant un frozenset d'états. Elles
            partitionnent l'ensemble des états.

        Complexity
        ----------
        O(|Q| + |E|)

        References
        ----------
        R. Tarjan, Depth-first search and linear graph algorithms, 1972.
        """
        return _tarjan(self.states, _build_graph(self._edges()))

    # ------------------------------------------------------------------
    # 11 et 12. Cycles
    # ------------------------------------------------------------------

    def has_cycle(self) -> bool:
        """Détecter l'existence d'un cycle (n°11).

        Les boucles et les cycles d'ε-transitions comptent. Tous les états
        sont explorés, accessibles ou non.

        Returns
        -------
        bool
            True si un parcours en profondeur trouve une arête de retour.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        graph = _build_graph(self._edges())
        return _has_back_edge(graph, sorted(self.states, key=repr))

    def has_cycle_from(self, state: State) -> bool:
        """Détecter un cycle accessible depuis un état (n°12).

        Parameters
        ----------
        state : état de départ (``ValueError`` s'il est inconnu).

        Returns
        -------
        bool
            True si un cycle est atteignable depuis ``state``.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        self._check_state(state)
        return _has_back_edge(_build_graph(self._edges()), [state])

    # ------------------------------------------------------------------
    # 13 et 14. Langage vide, fini ou infini
    # ------------------------------------------------------------------

    def is_empty(self) -> bool:
        """Décider si le langage reconnu est vide (n°13).

        Returns
        -------
        bool
            True si aucun état accessible n'est final.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        return not (self.accessible_states() & self._finals())

    def is_infinite(self) -> bool:
        """Décider si le langage reconnu est infini (n°14).

        Le langage est infini si, parmi les états utiles, un cycle lit au
        moins une lettre. Un cycle formé seulement d'ε-transitions ne suffit
        pas. Pour un GNFA, les étiquettes sont d'abord développées en NFA :
        une étiquette comme ``a*`` rend donc le langage infini.

        Returns
        -------
        bool
            True si le langage est infini.

        Complexity
        ----------
        O(|Q| + |E|) sur l'ε-NFA obtenu (pour un GNFA, étiquettes
        développées).

        References
        ----------
        Hopcroft, Motwani & Ullman.
        """
        edges, initial, finals = self._symbol_view()
        accessible = _explore(_build_graph(edges), [initial])
        coaccessible = _explore(_build_graph(_reverse(edges)), finals)
        useful = accessible & coaccessible
        inside = [e for e in edges if e[0] in useful and e[2] in useful]
        component = {
            state: number
            for number, members in enumerate(
                _tarjan(useful, _build_graph(inside))
            )
            for state in members
        }
        return any(
            label != EPSILON and component[source] == component[target]
            for source, label, target in inside
        )

    def is_finite(self) -> bool:
        """Décider si le langage reconnu est fini (n°14).

        Returns
        -------
        bool
            True si le langage n'est pas infini.

        Complexity
        ----------
        Identique à ``is_infinite``.
        """
        return not self.is_infinite()

    # ------------------------------------------------------------------
    # 15. Reconnaissance d'un mot
    # ------------------------------------------------------------------

    def _symbol_view(self) -> Tuple[List[Edge], State, FrozenSet[State]]:
        """Voir l'automate comme un ε-NFA : (arêtes, initial, finaux).

        Pour un GNFA, chaque étiquette régulière est remplacée par un NFA
        équivalent relié par des ε-transitions (états renommés pour éviter
        les collisions).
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
                (rename(p), a, rename(q)) for p, a, q in _nfa_edges(nfa)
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

    def accepts(self, word: str) -> bool:
        """Reconnaître un mot en simulant l'automate (n°15).

        Un mot contenant un symbole hors de l'alphabet est rejeté.

        Parameters
        ----------
        word : mot à lire.

        Returns
        -------
        bool
            True si le mot appartient au langage.

        Complexity
        ----------
        O((n + 1)·(|Q| + |E|)) avec n = |word| (sur l'ε-NFA simulé).

        References
        ----------
        Hopcroft, Motwani & Ullman.
        """
        if any(symbol not in self.input_symbols for symbol in word):
            return False
        _, _, finals = self._symbol_view()
        return bool(self._run(word)[-1] & finals)

    # ------------------------------------------------------------------
    # 33. Déterminisme
    # ------------------------------------------------------------------

    def is_deterministic(self) -> bool:
        """Tester si chaque état a au plus une transition par symbole (n°33).

        Un DFA est toujours déterministe (même partiel). Un NFA l'est s'il
        n'a aucune ε-transition et au plus une cible par couple (état,
        symbole). Un GNFA l'est si toutes ses étiquettes sont des symboles
        isolés de l'alphabet, distincts pour un même état source.

        Returns
        -------
        bool
            True si l'automate est déterministe.

        Complexity
        ----------
        O(|Q| + |E|)

        References
        ----------
        Hopcroft, Motwani & Ullman.
        """
        if isinstance(self, GNFA):
            seen: Set[Tuple[State, str]] = set()
            for source, label, _ in self._edges():
                if label not in self.input_symbols or (source, label) in seen:
                    return False
                seen.add((source, label))
            return True
        if isinstance(self, DFA):
            return True
        for row in self.transitions.values():
            for label, targets in row.items():
                if len(targets) > 1 or (label == EPSILON and targets):
                    return False
        return True

    # ------------------------------------------------------------------
    # 34. ε-fermeture
    # ------------------------------------------------------------------

    def epsilon_closure(self, states: Any) -> FrozenSet[State]:
        """Calculer l'ε-fermeture d'un état ou d'un ensemble d'états (n°34).

        Seules les ε-transitions (étiquette ``""``) sont suivies. Si
        l'argument est un état de l'automate, il est traité comme un état
        unique (même si c'est un tuple ou un frozenset) ; sinon il doit
        être un itérable d'états.

        Parameters
        ----------
        states : un état, ou un itérable d'états (``ValueError`` si l'un
            d'eux est inconnu).

        Returns
        -------
        frozenset
            États atteignables par zéro ou plusieurs ε-transitions.

        Complexity
        ----------
        O(|Q| + |E|)

        References
        ----------
        Hopcroft, Motwani & Ullman.
        """
        try:
            single = states in self.states
        except TypeError:  # ensemble non hachable
            single = False
        if single:
            sources = [states]
        else:
            if isinstance(states, str):
                raise ValueError(f"État inconnu : {states!r}")
            sources = list(states)
            for state in sources:
                self._check_state(state)
        graph = _build_graph(e for e in self._edges() if e[1] == EPSILON)
        return _explore(graph, sources)
