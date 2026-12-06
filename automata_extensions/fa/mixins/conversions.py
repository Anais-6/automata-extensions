from typing import Any, Dict, FrozenSet, List, Tuple

from ...regex import (
    EMPTY,
    EPSILON,
    Regex,
    Symbol,
    concat,
    label_of,
    parse,
    star,
    union,
)
from ..._core import (
    Machine,
    build_gnfa,
    build_nfa,
    fresh_state,
    ordered,
    rebuild,
)


class ConversionMixin:
    """Conversions between DFA, NFA, GNFA and regular expressions."""

    __slots__ = ()

    def to_nfa(self):
        """Equivalent NFA (Thompson construction for a GNFA).

        Complexity: O(|Q| + |E|)
        """
        machine = Machine(self)
        if machine.kind == 'gnfa':
            return self.to_regex().to_nfa(self.input_symbols)
        moves: Dict[Any, set] = {}
        for q, a, r in machine.edges:
            moves.setdefault((q, a), set()).add(r)
        return build_nfa(machine.states, machine.alphabet, moves, machine.initial, machine.finals)

    def to_dfa(self):
        """Equivalent DFA (subset construction for NFA and GNFA).

        Complexity: O(2^|Q| |Σ|)
        """
        machine = Machine(self)
        if machine.kind == 'dfa':
            return rebuild(machine, machine.states, machine.edges)
        return self.determinize()

    def _labelled_graph(
        self, boundary: bool
    ) -> Tuple[Dict[Tuple[Any, Any], Regex], FrozenSet[Any], Any, FrozenSet[Any]]:
        machine = Machine(self)
        labels: Dict[Tuple[Any, Any], Regex] = {}

        def add(q, r, expr):
            labels[(q, r)] = union(labels.get((q, r), EMPTY), expr)

        for q, label, r in machine.edges:
            if machine.kind == 'gnfa':
                expr = parse(label)
            elif label == '':
                expr = EPSILON
            else:
                expr = Symbol(label)
            add(q, r, expr)
        states = set(machine.states)
        if not boundary:
            return labels, frozenset(states), machine.initial, machine.finals
        start = fresh_state(states, 'start')
        accept = fresh_state(states | {start}, 'accept')
        add(start, machine.initial, EPSILON)
        for f in machine.finals:
            add(f, accept, EPSILON)
        return labels, frozenset(states | {start, accept}), start, frozenset({accept})

    def to_gnfa(self):
        """GNFA with a fresh initial state and a fresh unique final state.

        Complexity: O(|Q|^2 + |E|)
        """
        machine = Machine(self)
        if machine.kind == 'gnfa':
            return rebuild(machine, machine.states, machine.edges)
        labels, states, start, finals = self._labelled_graph(True)
        text = {key: label_of(expr) for key, expr in labels.items()}
        return build_gnfa(states, machine.alphabet, text, start, next(iter(finals)))

    def eliminate_state(self, state: Any):
        """GNFA obtained by eliminating one state that is neither initial nor final.

        Complexity: O(|Q|^2)
        """
        gnfa = self.to_gnfa()
        machine = Machine(gnfa)
        if state not in machine.states:
            raise ValueError('unknown state: %r' % (state,))
        final = next(iter(machine.finals))
        if state == machine.initial or state == final:
            raise ValueError('cannot eliminate the initial or final state')
        labels, states, _, _ = gnfa._labelled_graph(False)
        labels = self._eliminate(dict(labels), state)
        text = {key: label_of(expr) for key, expr in labels.items()}
        return build_gnfa(
            set(states) - {state}, machine.alphabet, text, machine.initial, final
        )

    @staticmethod
    def _eliminate(labels: Dict[Tuple[Any, Any], Regex], q: Any) -> Dict[Tuple[Any, Any], Regex]:
        incoming = {p: labels.pop((p, r)) for (p, r) in list(labels) if r == q and p != q}
        outgoing = {r: labels.pop((p, r)) for (p, r) in list(labels) if p == q and r != q}
        loop = star(labels.pop((q, q), EMPTY))
        for p, e1 in incoming.items():
            for r, e2 in outgoing.items():
                labels[(p, r)] = union(labels.get((p, r), EMPTY), concat(e1, loop, e2))
        return labels

    def to_regex_elimination(self) -> Regex:
        """Regular expression by successive elimination of states.

        Complexity: O(|Q|^3) operations on expressions
        """
        labels, states, start, finals = self._labelled_graph(True)
        accept = next(iter(finals))
        remaining = [q for q in ordered(states) if q not in (start, accept)]
        while remaining:
            def cost(q):
                ins = sum(1 for (p, r) in labels if r == q and p != q)
                outs = sum(1 for (p, r) in labels if p == q and r != q)
                return (ins * outs, repr(q))

            q = min(remaining, key=cost)
            remaining.remove(q)
            labels = self._eliminate(labels, q)
        return labels.get((start, accept), EMPTY).simplify()

    def to_regex(self, method: str = 'elimination') -> Regex:
        """Regular expression of the language ('elimination' or 'arden').

        Complexity: O(|Q|^3) operations on expressions
        """
        if method == 'elimination':
            return self.to_regex_elimination()
        if method == 'arden':
            return self.to_regex_arden()
        raise ValueError('unknown method: %s' % method)
