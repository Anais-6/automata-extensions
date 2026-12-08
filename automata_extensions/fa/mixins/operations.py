"""Trace, voisinage, sous-automate, complétude, complément (n°16 à 22),
minimisation, déterminisation, miroir et suppression des ε (n°32, 35-37).

Référence : Hopcroft, Motwani et Ullman, *Introduction to Automata
Theory, Languages, and Computation*.
"""

from collections import deque
from typing import Any, Dict, FrozenSet, Iterable, Set, Tuple

from automata.fa.dfa import DFA
from automata.fa.gnfa import GNFA

from .analyse import Stepper, _build_graph, _explore, _reverse

State = Any
EPSILON = ""
Table = Dict[Any, Dict[str, Any]]


def subset_construction(
    automaton: Any, symbols: Iterable[str]
) -> Tuple[FrozenSet[Any], Table, Set[Any]]:
    """Déterminiser paresseusement un automate sur un alphabet donné.

    Seuls les ensembles d'états accessibles sont construits. L'ensemble
    vide joue le rôle d'état puits. Fonctionne pour un DFA, un NFA (avec
    ε-transitions) et un GNFA.

    Returns
    -------
    tuple
        (état initial, table de transitions complète, états finaux), les
        états étant des frozensets d'états de l'automate.

    Complexity
    ----------
    O(2^n · |Σ| · (n + m)) au pire, pour n états et m arêtes.
    """
    edges, initial, finals = automaton._symbol_view()
    step = Stepper(edges)
    start = step.closure([initial])
    letters = sorted(symbols)
    table: Table = {}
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


def reverse_subsets(
    edges: Any, initial: Any, finals: Iterable[Any], symbols: Iterable[str]
) -> Tuple[FrozenSet[Any], Table, Set[Any]]:
    """Déterminiser le miroir d'un automate en une seule passe.

    Équivalent à ``subset_construction`` appliquée à l'automate dont on a
    retourné les arêtes, mais sans état artificiel : l'ensemble initial
    est l'ε-fermeture (inversée) des états finaux, et un ensemble est
    final s'il contient l'état initial de l'automate d'origine. C'est
    l'étape élémentaire de l'algorithme de Brzozowski.

    Returns
    -------
    tuple
        (ensemble initial, table complète, ensembles finaux).

    Complexity
    ----------
    O(2^n · |Σ| · (n + m)) au pire, pour n états et m arêtes.
    """
    step = Stepper([(target, a, source) for source, a, target in edges])
    start = step.closure(finals)
    table: Table = {}
    accepting: Set[Any] = set()
    stack = [start]
    while stack:
        current = stack.pop()
        if current in table:
            continue
        if initial in current:
            accepting.add(current)
        table[current] = {a: step.move(current, a) for a in sorted(symbols)}
        stack.extend(table[current].values())
    return start, table, accepting


def relabel(
    start: Any, table: Table, accepting: Set[Any]
) -> Tuple[int, Table, Set[int]]:
    """Renommer les états en entiers 0, 1, 2... dans l'ordre d'un BFS."""
    number = {start: 0}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        for symbol in sorted(table[state]):
            target = table[state][symbol]
            if target not in number:
                number[target] = len(number)
                queue.append(target)
    new_table = {
        number[q]: {a: number[t] for a, t in row.items()}
        for q, row in table.items()
        if q in number
    }
    return 0, new_table, {number[q] for q in accepting if q in number}


def _hopcroft(
    states: FrozenSet[Any],
    symbols: Iterable[str],
    delta: Table,
    finals: FrozenSet[Any],
) -> Set[FrozenSet[Any]]:
    """Partition de Hopcroft d'un DFA complet dont tous les états sont
    accessibles : retourne les classes d'états équivalents.

    Complexity
    ----------
    O(|Σ|·n·log n) avec les structures indexées utilisées ici.
    """
    symbols = sorted(symbols)
    before: Dict[Tuple[str, Any], Set[Any]] = {}
    for state in states:
        for symbol in symbols:
            before.setdefault((symbol, delta[state][symbol]), set()).add(state)
    blocks: Dict[int, Set[Any]] = {}
    for members in (set(finals), set(states) - set(finals)):
        if members:
            blocks[len(blocks)] = members
    block_of = {q: i for i, members in blocks.items() for q in members}
    waiting = {min(blocks, key=lambda i: len(blocks[i]))}
    while waiting:
        splitter = set(blocks[waiting.pop()])
        for symbol in symbols:
            touched: Dict[int, Set[Any]] = {}
            for target in splitter:
                for state in before.get((symbol, target), ()):
                    touched.setdefault(block_of[state], set()).add(state)
            for index, inside in touched.items():
                if len(inside) == len(blocks[index]):
                    continue
                new = len(blocks)
                blocks[index] -= inside
                blocks[new] = inside
                for state in inside:
                    block_of[state] = new
                if index in waiting:
                    waiting.add(new)
                else:
                    waiting.add(min(index, new, key=lambda i: len(blocks[i])))
    return {frozenset(members) for members in blocks.values()}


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

    # ------------------------------------------------------------------
    # 21. Complétion
    # ------------------------------------------------------------------

    def complete(self) -> "OperationsMixin":
        """Compléter l'automate avec un état puits (n°21).

        Un état puits est ajouté (nommé ``"puits"``, avec des ``'``
        supplémentaires si ce nom existe déjà) et reçoit toutes les
        transitions manquantes. Aucun puits n'est ajouté si l'automate est
        déjà complet.

        Returns
        -------
        OperationsMixin
            Nouvel automate complet du même type, de même langage.

        Raises
        ------
        NotImplementedError
            Pour un GNFA.

        Complexity
        ----------
        O(|Q|·|Σ| + |E|)
        """
        self._refuse_generalized()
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

    # ------------------------------------------------------------------
    # 22. Complément
    # ------------------------------------------------------------------

    def complement(
        self, *, retain_names: bool = False, minify: bool = False
    ) -> "OperationsMixin":
        """Construire le complément du langage (n°22).

        Un DFA est complété, puis ses états finaux et non finaux sont
        échangés. Un NFA ou un GNFA est d'abord déterminisé (états
        renommés 0, 1, 2...). Cette méthode remplace ``DFA.complement`` de
        la bibliothèque : mêmes arguments, mais ``minify`` vaut False par
        défaut pour garder la construction du cours.

        Parameters
        ----------
        retain_names : conserver les noms d'états lors de la minimisation.
        minify : minimiser le résultat avec ``DFA.minify``.

        Returns
        -------
        OperationsMixin
            Nouveau DFA complet reconnaissant Σ* privé du langage.

        Complexity
        ----------
        O(|Q|·|Σ| + |E|) pour un DFA, exponentielle sinon (hors
        minimisation).

        References
        ----------
        Hopcroft, Motwani & Ullman.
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

            start, table, accepting = relabel(
                *subset_construction(self, self.input_symbols)
            )
            result = ExtendedDFA(
                states=set(table),
                input_symbols=set(self.input_symbols),
                transitions=table,
                initial_state=start,
                final_states=set(table) - accepting,
            )
        return result.minify(retain_names=retain_names) if minify else result

    # ------------------------------------------------------------------
    # 35. Déterminisation
    # ------------------------------------------------------------------

    def determinize(self, *, rename: bool = False) -> "OperationsMixin":
        """Construire le DFA des sous-ensembles d'états accessibles (n°35).

        L'état initial est l'ε-fermeture de l'état initial ; seuls les
        sous-ensembles accessibles sont construits. L'ensemble vide, s'il
        est atteint, joue le rôle de puits : le DFA obtenu est complet.

        Parameters
        ----------
        rename : renommer les états en entiers 0, 1, 2... (ordre de
            parcours en largeur). Toujours fait pour un GNFA, dont les
            ensembles contiendraient des états internes.

        Returns
        -------
        OperationsMixin
            Nouveau DFA complet de même langage. Par défaut, ses états
            sont des frozensets d'états de l'automate.

        Complexity
        ----------
        O(2^n · |Σ| · (n + m)) au pire, pour n états et m arêtes.

        References
        ----------
        Rabin & Scott (1959) ; Hopcroft, Motwani & Ullman.
        """
        from ..dfa import ExtendedDFA

        start, table, accepting = subset_construction(
            self, self.input_symbols
        )
        if rename or isinstance(self, GNFA):
            start, table, accepting = relabel(start, table, accepting)
        return ExtendedDFA(
            states=set(table),
            input_symbols=set(self.input_symbols),
            transitions=table,
            initial_state=start,
            final_states=accepting,
        )

    # ------------------------------------------------------------------
    # 52. NFA -> DFA
    # ------------------------------------------------------------------

    def nfa_to_dfa(
        self, *, complete: bool = True, rename: bool = True
    ) -> "OperationsMixin":
        """Convertir un NFA en DFA par construction des sous-ensembles (n°52).

        Chaque état du DFA est un ensemble d'états du NFA. L'état initial
        est l'ε-fermeture de l'état initial ; la transition de S par a mène
        à l'ε-fermeture des cibles de a depuis S ; S est final s'il
        contient un état final. Seuls les ensembles accessibles sont
        construits.

        Parameters
        ----------
        complete : si ``False``, l'ensemble vide (puits) est supprimé et
            le DFA est partiel.
        rename : renommer les états en entiers 0, 1, 2... (ordre de
            parcours en largeur) ; sinon ils sont des frozensets d'états
            de l'automate (toujours renommés pour un GNFA).

        Returns
        -------
        OperationsMixin
            Nouveau DFA de même langage.

        Complexity
        ----------
        O(2^n · |Σ| · (n + m)) au pire, pour n états et m arêtes.

        References
        ----------
        M. Rabin & D. Scott, Finite automata and their decision problems,
        1959.
        """
        from ..dfa import ExtendedDFA

        start, table, accepting = subset_construction(
            self, self.input_symbols
        )
        if not complete:
            table = {
                state: {
                    a: target
                    for a, target in row.items()
                    if target != frozenset()
                }
                for state, row in table.items()
                if state != frozenset()
            }
            accepting = accepting & set(table)
        if rename or isinstance(self, GNFA):
            start, table, accepting = relabel(start, table, accepting)
        return ExtendedDFA(
            states=set(table),
            input_symbols=set(self.input_symbols),
            transitions=table,
            initial_state=start,
            final_states=accepting,
            allow_partial=not complete,
        )

    # ------------------------------------------------------------------
    # 32. Minimisation
    # ------------------------------------------------------------------

    def minimize(self) -> "OperationsMixin":
        """Construire le DFA minimal complet de même langage (n°32).

        L'automate est déterminisé s'il ne l'est pas, complété, réduit à
        ses états accessibles, puis les états équivalents sont fusionnés
        par l'algorithme de Hopcroft. Les états du résultat sont les
        entiers 0, 1, 2... (ordre de parcours en largeur) ; il contient au
        plus un état puits.

        Returns
        -------
        OperationsMixin
            Nouveau DFA complet, unique à isomorphisme près.

        Complexity
        ----------
        O(|Σ|·n·log n) pour un DFA de n états (hors déterminisation).

        References
        ----------
        J. Hopcroft, An n log n algorithm for minimizing states in a
        finite automaton, 1971.
        """
        from ..dfa import ExtendedDFA

        machine = self if isinstance(self, DFA) else self.determinize()
        full = machine.complete()
        accessible = full.accessible_states()
        symbols = sorted(full.input_symbols)
        finals = frozenset(full.final_states) & accessible
        classes = _hopcroft(accessible, symbols, full.transitions, finals)
        class_of = {q: members for members in classes for q in members}
        table = {
            members: {
                a: class_of[full.transitions[next(iter(members))][a]]
                for a in symbols
            }
            for members in classes
        }
        accepting = {members for members in classes if members & finals}
        start, table, accepting = relabel(
            class_of[full.initial_state], table, accepting
        )
        return ExtendedDFA(
            states=set(table),
            input_symbols=set(self.input_symbols),
            transitions=table,
            initial_state=start,
            final_states=accepting,
        )

    # ------------------------------------------------------------------
    # 50. Automate de Brzozowski
    # ------------------------------------------------------------------

    def brzozowski_minimize(self) -> "OperationsMixin":
        """Minimiser par l'algorithme de Brzozowski (n°50).

        On calcule déterminisation ∘ miroir ∘ déterminisation ∘ miroir :
        la première déterminisation du miroir donne un DFA accessible
        reconnaissant le langage miroir ; le miroir de celui-ci, déterminisé
        à son tour, est le DFA minimal du langage d'origine. Aucun test
        d'équivalence d'états n'est nécessaire, à la différence de
        ``minimize`` (Hopcroft). L'automate d'origine peut être
        quelconque (DFA partiel, NFA avec ε, GNFA).

        Returns
        -------
        OperationsMixin
            Nouveau DFA complet, minimal, d'états 0, 1, 2... ; il est
            isomorphe à ``minimize()``.

        Complexity
        ----------
        O(2^n · |Σ| · (n + m)) au pire pour n états et m arêtes (chaque
        déterminisation peut être exponentielle) ; polynomial si les deux
        passes restent petites.

        References
        ----------
        J. A. Brzozowski, Canonical regular expressions and minimal state
        graphs for definite events, 1962.
        """
        from ..dfa import ExtendedDFA

        edges, initial, finals = self._symbol_view()
        symbols = self.input_symbols
        mid_start, mid_table, mid_final = reverse_subsets(
            edges, initial, finals, symbols
        )
        mid_edges = [
            (source, a, target)
            for source, row in mid_table.items()
            for a, target in row.items()
        ]
        start, table, accepting = reverse_subsets(
            mid_edges, mid_start, mid_final, symbols
        )
        start, table, accepting = relabel(start, table, accepting)
        return ExtendedDFA(
            states=set(table),
            input_symbols=set(symbols),
            transitions=table,
            initial_state=start,
            final_states=accepting,
        )

    # ------------------------------------------------------------------
    # 36. Reverse (miroir)
    # ------------------------------------------------------------------

    def reverse(self) -> "OperationsMixin":
        """Construire l'automate du langage miroir (n°36).

        Chaque transition est retournée et les rôles de l'état initial et
        des états finaux sont échangés. Si l'automate n'a qu'un état
        final, celui-ci devient l'état initial ; sinon un nouvel état
        initial, relié par des ε-transitions aux anciens états finaux, est
        ajouté. Un GNFA est d'abord vu comme un ε-NFA.

        Returns
        -------
        OperationsMixin
            Nouveau NFA reconnaissant {w̃ : w ∈ L} (mots lus à l'envers).

        Complexity
        ----------
        O(|Q| + |E|)

        References
        ----------
        Hopcroft, Motwani & Ullman.
        """
        from ..nfa import ExtendedNFA  # import local : évite un cycle

        edges, initial, finals = self._symbol_view()
        states = set(self.states) | {initial} | set(finals)
        for source, _, target in edges:
            states |= {source, target}
        table: Dict[Any, Dict[str, Set[Any]]] = {q: {} for q in states}
        for source, label, target in edges:
            table[target].setdefault(label, set()).add(source)
        if len(finals) == 1:
            (start,) = finals
        else:
            start = "q_init"
            while start in states:
                start += "'"
            table[start] = {EPSILON: set(finals)} if finals else {}
            states.add(start)
        return ExtendedNFA(
            states=states,
            input_symbols=set(self.input_symbols),
            transitions=table,
            initial_state=start,
            final_states={initial},
        )

    # ------------------------------------------------------------------
    # 37. Suppression des ε-transitions
    # ------------------------------------------------------------------

    def remove_epsilon(self) -> "OperationsMixin":
        """Supprimer les ε-transitions en les propageant (n°37).

        Les états sont conservés. La transition de q par a mène à tous les
        états de l'ε-fermeture des cibles de a depuis l'ε-fermeture de q ;
        q devient final si son ε-fermeture contient un état final. Un GNFA
        est d'abord vu comme un ε-NFA (ses états internes sont ajoutés).

        Returns
        -------
        OperationsMixin
            Nouveau NFA sans ε-transition, de même langage.

        Complexity
        ----------
        O(|Q| · |Σ| · (|Q| + |E|))

        References
        ----------
        Hopcroft, Motwani & Ullman.
        """
        from ..nfa import ExtendedNFA  # import local : évite un cycle

        edges, initial, finals = self._symbol_view()
        states = set(self.states) | {initial} | set(finals)
        for source, _, target in edges:
            states |= {source, target}
        step = Stepper(edges)
        table: Dict[Any, Dict[str, Set[Any]]] = {}
        accepting: Set[Any] = set()
        for state in states:
            closed = step.closure([state])
            if closed & finals:
                accepting.add(state)
            table[state] = {}
            for symbol in sorted(self.input_symbols):
                targets = step.move(closed, symbol)
                if targets:
                    table[state][symbol] = set(targets)
        return ExtendedNFA(
            states=states,
            input_symbols=set(self.input_symbols),
            transitions=table,
            initial_state=initial,
            final_states=accepting,
        )
