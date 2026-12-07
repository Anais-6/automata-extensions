"""Produit, comparaisons, isomorphisme, préfixes, Nerode (n°23 à 31, 38).

Référence : Hopcroft, Motwani et Ullman, *Introduction to Automata
Theory, Languages, and Computation*.
"""

from collections import deque
from itertools import combinations
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple

from automata.fa.dfa import DFA

from .analyse import EPSILON
from .operations import relabel, subset_construction

State = Any
Edge = Tuple[State, str, State]


def _out_edges(edges: List[Edge]) -> Dict[State, List[Tuple[str, State]]]:
    """Indexer les arêtes par état source."""
    index: Dict[State, List[Tuple[str, State]]] = {}
    for source, label, target in edges:
        index.setdefault(source, []).append((label, target))
    return index


class RelationsMixin:
    """Produit, inclusion, égalité, isomorphisme, préfixe-clos, Nerode."""

    # ------------------------------------------------------------------
    # 23. Produit cartésien
    # ------------------------------------------------------------------

    def product(self, other: "RelationsMixin") -> "RelationsMixin":
        """Construire paresseusement le produit des couples accessibles (n°23).

        Un couple est final si ses deux composantes sont finales : le
        produit reconnaît l'intersection des langages. Les ε-transitions
        avancent une composante à la fois. L'alphabet du résultat est
        l'union des deux alphabets.

        Parameters
        ----------
        other : DFA ou NFA étendu (pas de GNFA).

        Returns
        -------
        RelationsMixin
            Un DFA (partiel) si les deux opérandes sont des DFA, un NFA
            sinon. Les états sont des couples.

        Complexity
        ----------
        O(|E1| · |E2|) au pire, seuls les couples accessibles étant créés.
        """
        self._refuse_generalized()
        other._refuse_generalized()
        deterministic = isinstance(self, DFA) and isinstance(other, DFA)
        left = _out_edges(self._edges())
        right = _out_edges(other._edges())
        start = (self.initial_state, other.initial_state)
        transitions: Dict[State, Dict[str, Any]] = {}
        stack = [start]
        while stack:
            pair = stack.pop()
            if pair in transitions:
                continue
            first, second = pair
            moves: List[Tuple[str, State]] = []
            for a, target in left.get(first, []):
                if a == EPSILON:
                    moves.append((a, (target, second)))
                    continue
                moves.extend(
                    (a, (target, other_target))
                    for b, other_target in right.get(second, [])
                    if b == a
                )
            moves.extend(
                (a, (first, target))
                for a, target in right.get(second, [])
                if a == EPSILON
            )
            row: Dict[str, Any] = {}
            for symbol, target in moves:
                if deterministic:
                    row[symbol] = target
                else:
                    row.setdefault(symbol, set()).add(target)
                stack.append(target)
            transitions[pair] = row
        finals = {
            (p, q)
            for p, q in transitions
            if p in self._finals() and q in other._finals()
        }
        symbols = set(self.input_symbols) | set(other.input_symbols)
        if deterministic:
            from ..dfa import ExtendedDFA

            return ExtendedDFA(
                states=set(transitions),
                input_symbols=symbols,
                transitions=transitions,
                initial_state=start,
                final_states=finals,
                allow_partial=True,
            )
        from ..nfa import ExtendedNFA

        return ExtendedNFA(
            states=set(transitions),
            input_symbols=symbols,
            transitions=transitions,
            initial_state=start,
            final_states=finals,
        )

    # ------------------------------------------------------------------
    # 24 et 25. Inclusion et égalité de langages
    # ------------------------------------------------------------------

    def _witness(
        self, other: "RelationsMixin", wanted: Callable[[bool, bool], bool]
    ) -> Optional[str]:
        """Plus court mot (ordre longueur puis alphabétique) tel que
        ``wanted(mot dans L1, mot dans L2)``, ou None s'il n'y en a pas.

        Les deux automates sont déterminisés sur l'union des alphabets,
        puis leur produit est parcouru en largeur.
        """
        symbols = set(self.input_symbols) | set(other.input_symbols)
        start1, table1, final1 = subset_construction(self, symbols)
        start2, table2, final2 = subset_construction(other, symbols)
        queue = deque([(start1, start2, "")])
        seen = {(start1, start2)}
        while queue:
            first, second, word = queue.popleft()
            if wanted(first in final1, second in final2):
                return word
            for symbol in sorted(symbols):
                pair = (table1[first][symbol], table2[second][symbol])
                if pair not in seen:
                    seen.add(pair)
                    queue.append((*pair, word + symbol))
        return None

    def language_counterexample(
        self, other: "RelationsMixin"
    ) -> Optional[str]:
        """Plus court mot de L(self) absent de L(other) (n°24).

        Returns
        -------
        str ou None
            Un contre-exemple à l'inclusion, ou None si L1 ⊆ L2.

        Complexity
        ----------
        Exponentielle au pire pour des NFA, O(|Q1|·|Q2|·|Σ|) pour des DFA.
        """
        return self._witness(other, lambda a, b: a and not b)

    def language_subset(self, other: "RelationsMixin") -> bool:
        """Tester l'inclusion L(self) ⊆ L(other) (n°24).

        Cela revient à tester le vide de L1 ∩ complément(L2).

        Returns
        -------
        bool
            True si tout mot de ``self`` est reconnu par ``other``.

        Complexity
        ----------
        Exponentielle au pire pour des NFA, polynomiale pour des DFA.
        """
        return self.language_counterexample(other) is None

    def language_disjoint(self, other: "RelationsMixin") -> bool:
        """Tester si les deux langages n'ont aucun mot commun (n°24).

        Returns
        -------
        bool
            True si l'intersection est vide.

        Complexity
        ----------
        Celle de ``language_subset``.
        """
        return self._witness(other, lambda a, b: a and b) is None

    def language_equals(self, other: "RelationsMixin") -> bool:
        """Tester l'égalité des langages par double inclusion (n°25).

        Returns
        -------
        bool
            True si les deux automates reconnaissent le même langage
            (même avec des alphabets différents).

        Complexity
        ----------
        Celle de deux tests d'inclusion.
        """
        return self.language_subset(other) and other.language_subset(self)

    def is_equivalent(self, other: "RelationsMixin") -> bool:
        """Synonyme de ``language_equals`` (n°25).

        Returns
        -------
        bool
            True si les langages sont égaux.

        Complexity
        ----------
        Celle de ``language_equals``.
        """
        return self.language_equals(other)

    def distinguishing_word(self, other: "RelationsMixin") -> Optional[str]:
        """Produire un plus court contre-exemple à l'équivalence (n°25).

        Returns
        -------
        str ou None
            Un mot reconnu par un seul des deux automates, ou None s'ils
            sont équivalents.

        Complexity
        ----------
        Celle de ``language_subset``.
        """
        return self._witness(other, lambda a, b: a != b)

    # ------------------------------------------------------------------
    # 26. Isomorphisme
    # ------------------------------------------------------------------

    def is_isomorphic(self, other: "RelationsMixin") -> bool:
        """Tester si deux automates sont égaux au renommage près (n°26).

        On cherche par retour arrière une bijection entre les états qui
        préserve l'état initial, les états finaux et toutes les arêtes
        étiquetées, après filtrage par une signature (initial, final,
        étiquettes sortantes et entrantes). Les automates sont comparés
        comme graphes étiquetés, quel que soit leur type. Les alphabets
        doivent être identiques.

        Returns
        -------
        bool
            True si une telle bijection existe.

        Complexity
        ----------
        Exponentielle au pire pour n états ; linéaire en pratique pour les
        DFA accessibles, où l'image de chaque état est forcée.
        """
        edges1, edges2 = self._edges(), other._edges()
        if (
            set(self.input_symbols) != set(other.input_symbols)
            or len(self.states) != len(other.states)
            or len(edges1) != len(edges2)
            or len(self._finals()) != len(other._finals())
        ):
            return False

        def describe(automaton: Any, edges: List[Edge]) -> Tuple[Dict, Dict]:
            links: Dict[Tuple[State, State], Set[str]] = {}
            out: Dict[State, List[str]] = {q: [] for q in automaton.states}
            into: Dict[State, List[str]] = {q: [] for q in automaton.states}
            for p, a, q in edges:
                links.setdefault((p, q), set()).add(a)
                out[p].append(a)
                into[q].append(a)
            signature = {
                q: (
                    q == automaton.initial_state,
                    q in automaton._finals(),
                    tuple(sorted(out[q])),
                    tuple(sorted(into[q])),
                )
                for q in automaton.states
            }
            return links, signature

        links1, signature1 = describe(self, edges1)
        links2, signature2 = describe(other, edges2)
        order = list(self.bfs())
        order += sorted(set(self.states) - set(order), key=repr)
        mapping: Dict[State, State] = {}
        used: Set[State] = set()

        def extend(position: int) -> bool:
            if position == len(order):
                return True
            state = order[position]
            for image in other.states:
                if image in used or signature1[state] != signature2[image]:
                    continue
                mapping[state] = image
                used.add(image)
                if all(
                    links1.get((state, q)) == links2.get((image, mapping[q]))
                    and links1.get((q, state))
                    == links2.get((mapping[q], image))
                    for q in mapping
                ) and extend(position + 1):
                    return True
                del mapping[state]
                used.discard(image)
            return False

        return extend(0)

    # ------------------------------------------------------------------
    # 27 et 28. Langages préfixe-clos
    # ------------------------------------------------------------------

    def _deterministic_table(self) -> Tuple[Any, Dict, Set]:
        """Table de transitions déterministe : (initial, table, finaux).

        Un DFA est utilisé tel quel (table éventuellement partielle) ; un
        NFA ou un GNFA est déterminisé et ses états renommés en entiers.
        """
        if isinstance(self, DFA):
            return (
                self.initial_state,
                {q: dict(row) for q, row in self.transitions.items()},
                set(self.final_states),
            )
        return relabel(*subset_construction(self, self.input_symbols))

    def is_prefix_closed(self) -> bool:
        """Tester si le langage est préfixe-clos (n°27).

        Tous les états utiles (accessibles et coaccessibles) de l'automate
        déterministe doivent être finaux. Le langage vide est préfixe-clos.

        Returns
        -------
        bool
            True si tout préfixe d'un mot du langage est dans le langage.

        Complexity
        ----------
        O(|Q| + |E|) pour un DFA, exponentielle sinon.
        """
        start, table, accepting = self._deterministic_table()
        reverse: Dict[Any, List[Any]] = {}
        reached: Set[Any] = set()
        stack = [start]
        while stack:
            state = stack.pop()
            if state in reached:
                continue
            reached.add(state)
            for target in table.get(state, {}).values():
                reverse.setdefault(target, []).append(state)
                stack.append(target)
        useful: Set[Any] = set()
        stack = [q for q in accepting if q in reached]
        while stack:
            state = stack.pop()
            if state not in useful:
                useful.add(state)
                stack.extend(reverse.get(state, []))
        return useful <= accepting

    def prefix_closed_sublanguage(self) -> "RelationsMixin":
        """Construire le plus grand sous-langage préfixe-clos (n°28).

        On ne garde que les transitions entre états finaux : un mot est
        conservé si tous ses préfixes sont dans le langage.

        Returns
        -------
        RelationsMixin
            Nouveau DFA (partiel). Son langage est vide si ε n'est pas
            reconnu. Les noms d'états d'un DFA sont conservés.

        Complexity
        ----------
        O(|Q|·|Σ| + |E|) pour un DFA, exponentielle sinon.
        """
        from ..dfa import ExtendedDFA

        start, table, accepting = self._deterministic_table()
        transitions: Dict[State, Dict[str, Any]] = {}
        stack = [start]
        while stack:
            state = stack.pop()
            if state in transitions:
                continue
            transitions[state] = {
                a: t
                for a, t in table.get(state, {}).items()
                if state in accepting and t in accepting
            }
            stack.extend(transitions[state].values())
        return ExtendedDFA(
            states=set(transitions),
            input_symbols=set(self.input_symbols),
            transitions=transitions,
            initial_state=start,
            final_states=set(transitions) & accepting,
            allow_partial=True,
        )

    # ------------------------------------------------------------------
    # 29 et 30. États distinguables et classes d'équivalence
    # ------------------------------------------------------------------

    def distinguishable_pairs(self) -> FrozenSet[FrozenSet[State]]:
        """Calculer les couples d'états distinguables d'un DFA (n°29).

        On marque les couples (final, non final), puis on propage le
        marquage aux couples dont une transition mène à un couple marqué,
        à l'aide des transitions inverses. Un DFA incomplet est complété
        au préalable ; le puits ajouté n'apparaît pas dans le résultat.

        Returns
        -------
        frozenset
            Paires ``frozenset({p, q})`` d'états distinguables.

        Raises
        ------
        TypeError
            Si l'automate n'est pas un DFA (déterminiser d'abord).

        Complexity
        ----------
        O(|Σ|·|Q|²)

        References
        ----------
        Hopcroft, Motwani & Ullman (table-filling algorithm).
        """
        if not isinstance(self, DFA):
            raise TypeError("Défini sur un DFA : déterminiser d'abord.")
        full = self.complete()
        symbols = sorted(full.input_symbols)
        before: Dict[Tuple[State, str], List[State]] = {}
        for state in full.states:
            for symbol in symbols:
                target = full.transitions[state][symbol]
                before.setdefault((target, symbol), []).append(state)
        finals = set(full.final_states)
        marked: Set[FrozenSet[State]] = set()
        queue: deque = deque()
        for pair in combinations(full.states, 2):
            if len(finals & set(pair)) == 1:
                marked.add(frozenset(pair))
                queue.append(frozenset(pair))
        while queue:
            first, second = tuple(queue.popleft())
            for symbol in symbols:
                for p in before.get((first, symbol), []):
                    for q in before.get((second, symbol), []):
                        pair = frozenset((p, q))
                        if p != q and pair not in marked:
                            marked.add(pair)
                            queue.append(pair)
        original = frozenset(self.states)
        return frozenset(pair for pair in marked if pair <= original)

    def myhill_nerode_classes(self) -> FrozenSet[FrozenSet[State]]:
        """Partitionner les états d'un DFA en classes équivalentes (n°30).

        Deux états sont dans la même classe s'ils ne sont pas
        distinguables. Tous les états sont classés, inaccessibles compris.

        Returns
        -------
        frozenset
            Les classes (frozensets d'états), qui partitionnent les états.

        Raises
        ------
        TypeError
            Si l'automate n'est pas un DFA.

        Complexity
        ----------
        O(|Σ|·|Q|²) pour le marquage, puis O(|Q|²) pour les classes.
        """
        marked = self.distinguishable_pairs()
        return frozenset(
            frozenset(
                q
                for q in self.states
                if q == p or frozenset((p, q)) not in marked
            )
            for p in self.states
        )

    # ------------------------------------------------------------------
    # 31. Test de minimalité
    # ------------------------------------------------------------------

    def is_minimal(self) -> bool:
        """Tester si un DFA est minimal (n°31).

        Le DFA est comparé à sa complétion (voir ``complete``) : il est
        minimal si tous ses états sont accessibles et si chaque classe de
        Myhill-Nerode ne contient qu'un état. Un DFA partiel sans état
        mort est donc minimal si sa complétion l'est ; un DFA qui a un
        état mort explicite et des transitions manquantes ne l'est pas.

        Returns
        -------
        bool
            True si aucun état n'est inaccessible ni équivalent à un autre.

        Raises
        ------
        TypeError
            Si l'automate n'est pas un DFA (utiliser ``determinize``).

        Complexity
        ----------
        O(|Σ|·|Q|²)

        References
        ----------
        Hopcroft, Motwani & Ullman.
        """
        if not isinstance(self, DFA):
            raise TypeError("Défini sur un DFA : déterminiser d'abord.")
        full = self.complete()
        return full.accessible_states() == frozenset(full.states) and all(
            len(members) == 1 for members in full.myhill_nerode_classes()
        )

    # ------------------------------------------------------------------
    # 38. Langage universel
    # ------------------------------------------------------------------

    def is_universal(self) -> bool:
        """Décider si le langage est Σ* tout entier (n°38).

        On construit le complément (voir ``complement``) puis on teste si
        son langage est vide : L = Σ* si et seulement si Σ* \\ L = ∅.

        Returns
        -------
        bool
            True si l'automate accepte tous les mots de son alphabet.

        Complexity
        ----------
        O(|Q|·|Σ|) pour un DFA ; exponentielle pour un NFA (déterminisation).

        References
        ----------
        Hopcroft, Motwani & Ullman.
        """
        return self.complement().is_empty()
