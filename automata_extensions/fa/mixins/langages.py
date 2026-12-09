"""Opérations sur les langages : union, intersection, différence,
concaténation, étoile (n°42 à 46) et quotients (n°47 et 48).

Chaque opération construit un nouvel automate et ne modifie jamais ses
opérandes. Les alphabets des deux opérandes peuvent différer : le résultat
est défini sur leur union (un symbole inconnu d'un opérande n'y est
jamais lu). Un GNFA est accepté : il est d'abord ramené à un NFA sans
ε-transition (voir ``remove_epsilon``).

Référence : Hopcroft, Motwani et Ullman, *Introduction to Automata
Theory, Languages, and Computation*, chapitre 4 (propriétés de clôture).
"""

from typing import Any, Dict, FrozenSet, List, Set

from automata.fa.dfa import DFA

from .analyse import EPSILON
from .monoides import MonoidesMixin
from .morphismes import MorphismesMixin
from .operations import relabel, subset_construction
from .residuels import ResiduelsMixin

State = Any


class _Dead:
    """Composante « puits » d'un couple, pour un DFA partiel."""

    def __repr__(self) -> str:
        return "∅"

    __str__ = __repr__

    def __reduce__(self) -> str:
        """Copie et sérialisation renvoient toujours le même objet."""
        return "DEAD"


DEAD = _Dead()


class LangagesMixin(ResiduelsMixin, MorphismesMixin, MonoidesMixin):
    """Union, intersection, différence, concaténation, étoile, quotients."""

    # ------------------------------------------------------------------
    # Méthodes internes
    # ------------------------------------------------------------------

    def _plain(self) -> "LangagesMixin":
        """L'automate lui-même, ou un NFA équivalent pour un GNFA."""
        from automata.fa.gnfa import GNFA

        return self.remove_epsilon() if isinstance(self, GNFA) else self

    def _nfa(
        self,
        tables: List[Dict[State, Dict[str, Set[State]]]],
        initial: State,
        finals: Set[State],
        symbols: Set[str],
    ) -> "LangagesMixin":
        """Assembler un ExtendedNFA à partir de tables de transitions."""
        from ..nfa import ExtendedNFA

        transitions: Dict[State, Dict[str, Set[State]]] = {}
        for table in tables:
            transitions.update(table)
        return ExtendedNFA(
            states=set(transitions),
            input_symbols=symbols,
            transitions=transitions,
            initial_state=initial,
            final_states=finals,
        )

    @staticmethod
    def _tagged(machine: Any, tag: Any) -> Dict[State, Dict[str, Set[State]]]:
        """Table NFA de ``machine`` dont les états sont ``(tag, état)``."""
        table: Dict[State, Dict[str, Set[State]]] = {
            (tag, q): {} for q in machine.states
        }
        for source, label, target in machine._edges():
            table[(tag, source)].setdefault(label, set()).add((tag, target))
        return table

    @staticmethod
    def _finish(result: Any, minify: bool) -> Any:
        return result.minimize() if minify else result

    # ------------------------------------------------------------------
    # 42. Union
    # ------------------------------------------------------------------

    def union(self, other: "LangagesMixin", *, minify: bool = False):
        """Construire un automate reconnaissant L1 ∪ L2 (n°42).

        Deux DFA donnent un DFA complet par produit, un couple étant final
        si l'une de ses composantes l'est (une composante absente est un
        puits ``∅``). Dans les autres cas, on construit un NFA : un nouvel
        état initial ``start`` est relié par des ε-transitions aux deux
        états initiaux, dont les états sont étiquetés ``(0, q)`` et
        ``(1, q)``.

        Parameters
        ----------
        other : DFA, NFA ou GNFA étendu.
        minify : renvoyer le DFA minimal du résultat (états entiers).

        Returns
        -------
        LangagesMixin
            Nouvel automate, de langage L1 ∪ L2.

        Complexity
        ----------
        O(|Q1| + |Q2| + |E1| + |E2|) pour le NFA ;
        O(|Q1|·|Q2|·|Σ|) pour le produit de deux DFA.

        References
        ----------
        Hopcroft, Motwani & Ullman, théorème 4.4 (construction par
        produit) ; construction de Thompson pour l'union.
        """
        first, second = self._plain(), other._plain()
        symbols = set(first.input_symbols) | set(second.input_symbols)
        if isinstance(first, DFA) and isinstance(second, DFA):
            result = self._dfa_product(first, second, symbols)
        else:
            root = {
                "start": {
                    EPSILON: {
                        (0, first.initial_state),
                        (1, second.initial_state),
                    }
                }
            }
            result = self._nfa(
                [self._tagged(first, 0), self._tagged(second, 1), root],
                "start",
                {(0, q) for q in first._finals()}
                | {(1, q) for q in second._finals()},
                symbols,
            )
        return self._finish(result, minify)

    @staticmethod
    def _dfa_product(first: Any, second: Any, symbols: Set[str]):
        """Produit de deux DFA complété par un puits ``∅`` (union)."""
        from ..dfa import ExtendedDFA

        def step(machine: Any, state: State, symbol: str) -> State:
            if state is DEAD:
                return DEAD
            return machine.transitions.get(state, {}).get(symbol, DEAD)

        start = (first.initial_state, second.initial_state)
        table: Dict[State, Dict[str, State]] = {}
        stack = [start]
        while stack:
            pair = stack.pop()
            if pair in table:
                continue
            table[pair] = {
                a: (step(first, pair[0], a), step(second, pair[1], a))
                for a in sorted(symbols)
            }
            stack.extend(table[pair].values())
        finals = {
            (p, q)
            for p, q in table
            if p in first.final_states or q in second.final_states
        }
        return ExtendedDFA(
            states=set(table),
            input_symbols=set(symbols),
            transitions=table,
            initial_state=start,
            final_states=finals,
        )

    # ------------------------------------------------------------------
    # 43. Intersection
    # ------------------------------------------------------------------

    def intersection(self, other: "LangagesMixin", *, minify: bool = False):
        """Construire un automate reconnaissant L1 ∩ L2 (n°43).

        C'est le produit cartésien paresseux (voir ``product``) : un
        couple est final quand ses deux composantes le sont. Deux DFA
        donnent un DFA (partiel), sinon on obtient un NFA.

        Parameters
        ----------
        other : DFA, NFA ou GNFA étendu.
        minify : renvoyer le DFA minimal du résultat (états entiers).

        Returns
        -------
        LangagesMixin
            Nouvel automate, de langage L1 ∩ L2.

        Complexity
        ----------
        O(|E1| · |E2|) au pire.

        References
        ----------
        Hopcroft, Motwani & Ullman, théorème 4.8.
        """
        result = self._plain().product(other._plain())
        return self._finish(result, minify)

    # ------------------------------------------------------------------
    # 44. Différence
    # ------------------------------------------------------------------

    def difference(self, other: "LangagesMixin", *, minify: bool = False):
        """Construire un automate reconnaissant L1 ∖ L2 (n°44).

        On intersecte le premier automate avec le complément du second,
        pris par rapport à l'union des deux alphabets : le second est
        déterminisé et complété sur cet alphabet, puis ses états finaux et
        non finaux sont échangés.

        Parameters
        ----------
        other : DFA, NFA ou GNFA étendu.
        minify : renvoyer le DFA minimal du résultat (états entiers).

        Returns
        -------
        LangagesMixin
            Nouvel automate, de langage L1 ∖ L2.

        Complexity
        ----------
        O(|E1| · |Σ| · 2^|Q2|) au pire (déterminisation de l'opérande).

        References
        ----------
        Hopcroft, Motwani & Ullman, théorème 4.10.
        """
        from ..dfa import ExtendedDFA

        first, second = self._plain(), other._plain()
        symbols = set(first.input_symbols) | set(second.input_symbols)
        start, table, accepting = relabel(
            *subset_construction(second, symbols)
        )
        complement = ExtendedDFA(
            states=set(table),
            input_symbols=set(symbols),
            transitions=table,
            initial_state=start,
            final_states=set(table) - accepting,
        )
        return self._finish(first.product(complement), minify)

    # ------------------------------------------------------------------
    # 45. Concaténation
    # ------------------------------------------------------------------

    def concatenate(self, other: "LangagesMixin", *, minify: bool = False):
        """Construire un automate reconnaissant L1·L2 (n°45).

        Les états sont étiquetés ``(0, q)`` pour le premier automate et
        ``(1, q)`` pour le second ; chaque état final du premier est relié
        par une ε-transition à l'état initial du second, dont les états
        finaux sont les seuls finaux du résultat.

        Parameters
        ----------
        other : DFA, NFA ou GNFA étendu.
        minify : renvoyer le DFA minimal du résultat (états entiers).

        Returns
        -------
        LangagesMixin
            Nouveau NFA de langage L1·L2.

        Complexity
        ----------
        O(|Q1| + |Q2| + |E1| + |E2|)

        References
        ----------
        Hopcroft, Motwani & Ullman, théorème 3.7 (construction de
        l'automate de la concaténation).
        """
        first, second = self._plain(), other._plain()
        table_first = self._tagged(first, 0)
        for state in first._finals():
            table_first[(0, state)].setdefault(EPSILON, set()).add(
                (1, second.initial_state)
            )
        result = self._nfa(
            [table_first, self._tagged(second, 1)],
            (0, first.initial_state),
            {(1, q) for q in second._finals()},
            set(first.input_symbols) | set(second.input_symbols),
        )
        return self._finish(result, minify)

    concat = concatenate

    # ------------------------------------------------------------------
    # 46. Étoile de Kleene
    # ------------------------------------------------------------------

    def star(self, *, minify: bool = False):
        """Construire un automate reconnaissant L* (n°46).

        On ajoute un nouvel état ``start``, à la fois initial et final,
        relié par une ε-transition à l'ancien état initial ; chaque ancien
        état final est relié par une ε-transition à ``start``. Les états
        d'origine sont conservés.

        Parameters
        ----------
        minify : renvoyer le DFA minimal du résultat (états entiers).

        Returns
        -------
        LangagesMixin
            Nouveau NFA de langage L*.

        Complexity
        ----------
        O(|Q| + |E|)

        References
        ----------
        Hopcroft, Motwani & Ullman, théorème 3.7 (construction de
        l'automate de l'étoile).
        """
        machine = self._plain()
        fresh = "start"
        while fresh in machine.states:
            fresh += "'"
        table: Dict[State, Dict[str, Set[State]]] = {
            q: {} for q in machine.states
        }
        for source, label, target in machine._edges():
            table[source].setdefault(label, set()).add(target)
        for state in machine._finals():
            table[state].setdefault(EPSILON, set()).add(fresh)
        table[fresh] = {EPSILON: {machine.initial_state}}
        result = self._nfa(
            [table],
            fresh,
            {fresh},
            set(machine.input_symbols),
        )
        return self._finish(result, minify)

    kleene_star = star

    # ------------------------------------------------------------------
    # 47. Quotient à gauche
    # ------------------------------------------------------------------

    def left_quotient(self, word: str, *, minify: bool = False):
        """Construire l'automate du quotient à gauche u⁻¹L (n°47).

        u⁻¹L = {v : uv ∈ L}. On lit ``word`` depuis l'état initial (avec
        les ε-fermetures) : l'ensemble S des états atteints devient
        l'ensemble des états de départ, et on ne garde que les états
        accessibles depuis S. Un DFA donne un DFA (partiel) ; pour un NFA,
        un nouvel état initial ``start`` est relié par ε aux états de S
        quand il y en a plusieurs. Si le mot ne peut pas être lu (ou
        contient un symbole hors de l'alphabet), le quotient est vide.

        Parameters
        ----------
        word : mot u à retirer au début des mots du langage.
        minify : renvoyer le DFA minimal du résultat (états entiers).

        Returns
        -------
        LangagesMixin
            Nouvel automate de langage u⁻¹L, de même alphabet.

        Complexity
        ----------
        O(|u|·(|Q| + |E|)) pour la lecture, puis O(|Q| + |E|).

        References
        ----------
        Hopcroft, Motwani & Ullman ; Brzozowski (1964), dérivées d'un
        langage.
        """
        machine = self._plain()
        reached = machine._run(word)[-1]
        if isinstance(machine, DFA):
            result = self._left_dfa(machine, reached)
        else:
            result = self._left_nfa(machine, reached)
        return self._finish(result, minify)

    @staticmethod
    def _left_dfa(machine: Any, reached: FrozenSet[State]):
        from ..dfa import ExtendedDFA

        if reached:
            (start,) = reached
            keep = machine.reachable_states(start)
            table: Dict[State, Dict[str, State]] = {q: {} for q in keep}
            for source, label, target in machine._edges():
                if source in keep:
                    table[source][label] = target
        else:  # mot illisible : un seul état, non final
            start, keep = machine.initial_state, {machine.initial_state}
            table = {start: {}}
        finals = set(machine.final_states) & set(keep) if reached else set()
        return ExtendedDFA(
            states=set(keep),
            input_symbols=set(machine.input_symbols),
            transitions=table,
            initial_state=start,
            final_states=finals,
            allow_partial=True,
        )

    @staticmethod
    def _left_nfa(machine: Any, reached: FrozenSet[State]):
        from ..nfa import ExtendedNFA

        keep: Set[State] = set()
        for state in reached:
            keep |= machine.reachable_states(state)
        table: Dict[State, Dict[str, Set[State]]] = {q: {} for q in keep}
        for source, label, target in machine._edges():
            if source in keep:
                table[source].setdefault(label, set()).add(target)
        if len(reached) == 1:
            (start,) = reached
        elif reached:
            start = "start"
            while start in keep:
                start += "'"
            table[start] = {EPSILON: set(reached)}
            keep.add(start)
        else:  # mot illisible : un seul état, non final
            start = machine.initial_state
            keep, table = {start}, {start: {}}
        finals = set(machine.final_states) & set(keep) if reached else set()
        return ExtendedNFA(
            states=set(keep),
            input_symbols=set(machine.input_symbols),
            transitions=table,
            initial_state=start,
            final_states=finals,
        )

    # ------------------------------------------------------------------
    # 48. Quotient à droite
    # ------------------------------------------------------------------

    def right_quotient(self, word: str, *, minify: bool = False):
        """Construire l'automate du quotient à droite L/u (n°48).

        L/u = {v : vu ∈ L}. Construction duale du n°47, via l'automate
        renversé : L/u est le miroir du quotient à gauche de ũ (le mot u
        lu à l'envers) dans le miroir de L, c'est-à-dire
        ``reverse(left_quotient(reverse(L), ũ))``.

        Parameters
        ----------
        word : mot u à retirer à la fin des mots du langage.
        minify : renvoyer le DFA minimal du résultat (états entiers).

        Returns
        -------
        LangagesMixin
            Nouveau NFA de langage L/u, de même alphabet.

        Complexity
        ----------
        O(|u|·(|Q| + |E|) + |Q| + |E|)

        References
        ----------
        Hopcroft, Motwani & Ullman, section sur les propriétés de clôture
        (quotient et renversement).
        """
        mirror = self._plain().reverse()
        result = mirror.left_quotient(word[::-1]).reverse()
        return self._finish(result, minify)
