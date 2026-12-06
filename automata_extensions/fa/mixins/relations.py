"""Produit, relations entre langages et équivalence d'états (n°23 à 30).

Référence : Hopcroft, Motwani et Ullman, *Introduction to Automata
Theory, Languages, and Computation*.
"""

from collections import deque
from itertools import combinations
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple

from automata.fa.dfa import DFA

from .analyse import EPSILON, Stepper
from .operations import subset_construction

State = Any


class RelationsMixin:
    """Comparaison d'automates et classes d'états."""

    # ------------------------------------------------------------------
    # 23. Produit cartésien
    # ------------------------------------------------------------------

    def product(self, other: "RelationsMixin") -> "RelationsMixin":
        """Construire le produit des couples accessibles (n°23).

        Les couples finaux sont ceux dont les deux composantes sont
        finales : le produit reconnaît l'intersection des langages.

        Parameters
        ----------
        other : DFA ou NFA étendu.

        Returns
        -------
        un DFA si les deux opérandes sont des DFA, un NFA sinon.

        Complexity
        ----------
        O(|Q1|·|Q2|·(|E1| + |E2|)) pour cette version pédagogique.
        """
        self._refuse_generalized()
        other._refuse_generalized()
        deterministic = isinstance(self, DFA) and isinstance(other, DFA)
        symbols = set(self.input_symbols) | set(other.input_symbols)
        left, right = self._edges(), other._edges()
        start = (self.initial_state, other.initial_state)
        transitions: Dict[State, Dict[str, Any]] = {}
        stack = [start]
        while stack:
            pair = stack.pop()
            if pair in transitions:
                continue
            first, second = pair
            moves: List[Tuple[str, State]] = []
            for p, a, q in left:
                if p != first:
                    continue
                if a == EPSILON:
                    moves.append((a, (q, second)))
                else:
                    moves.extend(
                        (a, (q, t))
                        for s, b, t in right
                        if s == second and b == a
                    )
            moves.extend(
                (a, (first, t))
                for s, a, t in right
                if s == second and a == EPSILON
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
            if p in self.final_states and q in other.final_states
        }
        if deterministic:
            from ..dfa import ExtendedDFA as result_class

            options: Dict[str, Any] = {"allow_partial": True}
        else:
            from ..nfa import ExtendedNFA as result_class

            options = {}
        return result_class(
            states=set(transitions),
            input_symbols=symbols,
            transitions=transitions,
            initial_state=start,
            final_states=finals,
            **options,
        )

    # ------------------------------------------------------------------
    # 24 et 25. Inclusion et égalité de langages
    # ------------------------------------------------------------------

    def _witness(
        self, other: "RelationsMixin", wanted: Callable[[bool, bool], bool]
    ) -> Optional[str]:
        """Chercher un plus court mot vérifiant ``wanted(in_L1, in_L2)``.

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

    def language_subset(self, other: "RelationsMixin") -> bool:
        """Tester l'inclusion L(self) ⊆ L(other) (n°24).

        Cela revient à tester le vide de L1 ∩ complément(L2).

        Returns
        -------
        True si tout mot de ``self`` est reconnu par ``other``.

        Complexity
        ----------
        Exponentielle au pire pour des NFA, polynomiale pour des DFA.
        """
        return self._witness(other, lambda a, b: a and not b) is None

    def language_equals(self, other: "RelationsMixin") -> bool:
        """Tester l'égalité des langages par double inclusion (n°25).

        Returns
        -------
        True si les deux automates reconnaissent le même langage.

        Complexity
        ----------
        Celle de deux tests d'inclusion.
        """
        return self.language_subset(other) and other.language_subset(self)

    def language_disjoint(self, other: "RelationsMixin") -> bool:
        """Tester si les deux langages n'ont aucun mot commun.

        Returns
        -------
        True si l'intersection est vide.

        Complexity
        ----------
        Celle d'un test d'inclusion.
        """
        return self._witness(other, lambda a, b: a and b) is None

    def distinguishing_word(
        self, other: "RelationsMixin"
    ) -> Optional[str]:
        """Produire un plus court contre-exemple à l'équivalence.

        Returns
        -------
        un mot reconnu par un seul des deux automates, ou None s'ils sont
        équivalents.

        Complexity
        ----------
        Celle d'un test d'inclusion.
        """
        return self._witness(other, lambda a, b: a != b)

    # ------------------------------------------------------------------
    # 26. Isomorphisme
    # ------------------------------------------------------------------

    def is_isomorphic(self, other: "RelationsMixin") -> bool:
        """Tester si deux automates sont égaux au renommage près (n°26).

        On cherche par retour arrière une bijection entre les états qui
        préserve l'état initial, les états finaux et les transitions.

        Returns
        -------
        True si une telle bijection existe.

        Complexity
        ----------
        O(n!·n) au pire pour n états ; l'élagage est efficace en pratique.
        """
        edges1, edges2 = self._edges(), other._edges()
        if (
            set(self.input_symbols) != set(other.input_symbols)
            or len(self.states) != len(other.states)
            or len(edges1) != len(edges2)
        ):
            return False

        def describe(automaton: Any) -> Tuple[Dict, Dict]:
            links: Dict[Tuple[State, State], Set[str]] = {}
            out: Dict[State, List[str]] = {q: [] for q in automaton.states}
            into: Dict[State, List[str]] = {q: [] for q in automaton.states}
            for p, a, q in automaton._edges():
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

        links1, signature1 = describe(self)
        links2, signature2 = describe(other)
        order = list(self.bfs())
        order += sorted(set(self.states) - set(order), key=repr)
        mapping: Dict[State, State] = {}

        def extend(position: int) -> bool:
            if position == len(order):
                return True
            state = order[position]
            for image in other.states:
                if image in mapping.values():
                    continue
                if signature1[state] != signature2[image]:
                    continue
                mapping[state] = image
                if all(
                    links1.get((state, q)) == links2.get((image, mapping[q]))
                    and links1.get((q, state))
                    == links2.get((mapping[q], image))
                    for q in mapping
                ) and extend(position + 1):
                    return True
                del mapping[state]
            return False

        return extend(0)

    # ------------------------------------------------------------------
    # 27 et 28. Langages préfixe-clos
    # ------------------------------------------------------------------

    def is_prefix_closed(self) -> bool:
        """Tester si le langage est préfixe-clos (n°27).

        Sur un DFA, tous les états utiles doivent être finaux. Pour un NFA
        ou un GNFA, le critère est appliqué à l'automate déterminisé.

        Returns
        -------
        True si tout préfixe d'un mot du langage est dans le langage.

        Complexity
        ----------
        O(|Q| + |E|) pour un DFA, exponentielle sinon.
        """
        if isinstance(self, DFA):
            return self.useful_states() <= frozenset(self.final_states)
        _, table, accepting = subset_construction(self, self.input_symbols)
        reverse: Dict[Any, List[Any]] = {}
        for source, row in table.items():
            for target in row.values():
                reverse.setdefault(target, []).append(source)
        useful: Set[Any] = set()
        stack = list(accepting)
        while stack:
            current = stack.pop()
            if current not in useful:
                useful.add(current)
                stack.extend(reverse.get(current, []))
        return useful <= accepting

    def prefix_closed_sublanguage(self) -> "RelationsMixin":
        """Construire le plus grand sous-langage préfixe-clos (n°28).

        On supprime les transitions menant à un état non final (après
        déterminisation pour un NFA ou un GNFA).

        Returns
        -------
        nouveau DFA. Son langage est vide si ε n'est pas reconnu.

        Complexity
        ----------
        O(|Q|·|Σ| + |E|) pour un DFA, exponentielle sinon.
        """
        from ..dfa import ExtendedDFA

        if isinstance(self, DFA):
            start = self.initial_state
            table = {q: dict(r) for q, r in self.transitions.items()}
            accepting = set(self.final_states)
        else:
            start, table, accepting = subset_construction(
                self, self.input_symbols
            )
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

        On marque les couples (final, non final), puis on raffine jusqu'à
        stabilité. Un DFA incomplet est complété au préalable.

        Returns
        -------
        frozenset de paires ``frozenset({p, q})``.

        Complexity
        ----------
        O(n⁴·|Σ|) au pire dans cette version itérative simple.
        """
        if not isinstance(self, DFA):
            raise TypeError("Défini sur un DFA : déterminiser d'abord.")
        full = self.complete()
        pairs = [frozenset(c) for c in combinations(full.states, 2)]
        marked: Set[FrozenSet[State]] = {
            pair for pair in pairs if len(pair & set(full.final_states)) == 1
        }
        changed = True
        while changed:
            changed = False
            for pair in pairs:
                if pair in marked:
                    continue
                p, q = pair
                if any(
                    frozenset(
                        (full.transitions[p][a], full.transitions[q][a])
                    )
                    in marked
                    for a in full.input_symbols
                ):
                    marked.add(pair)
                    changed = True
        states = frozenset(self.states)
        return frozenset(pair for pair in marked if pair <= states)

    def myhill_nerode_classes(self) -> FrozenSet[FrozenSet[State]]:
        """Partitionner les états d'un DFA en classes équivalentes (n°30).

        Tous les états sont classés, y compris les inaccessibles.

        Returns
        -------
        frozenset des classes (frozensets d'états indistinguables).

        Complexity
        ----------
        Dominée par ``distinguishable_pairs``.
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
