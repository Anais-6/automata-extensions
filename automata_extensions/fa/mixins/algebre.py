from collections import deque
from typing import Any, Dict

from ...equations import EquationSystem
from ...monoid import SyntacticMonoid, TransitionMonoid
from ...regex import EMPTY, EPSILON, Regex
from ..._core import Machine, build_dfa, ordered


class AlgebreMixin:
    """Algebraic objects: equation systems, residuals, monoids."""

    __slots__ = ()

    def equation_system(self) -> EquationSystem:
        """Linear system of rational equations associated with the automaton.

        Complexity: O(|Q|^2 + |E|)
        """
        labels, states, initial, finals = self._labelled_graph(False)
        constants = {q: EPSILON for q in finals}
        return EquationSystem(ordered(states), labels, constants)

    def to_regex_arden(self) -> Regex:
        """Regular expression by solving the equation system with Arden's lemma.

        Complexity: O(|Q|^3) operations on expressions
        """
        machine = Machine(self)
        solution = self.equation_system().solve()
        return solution.get(machine.initial, EMPTY)

    def residual_automaton(self):
        """Automaton whose states are the left quotients of the language.

        Complexity: O(|Q|^2 |Σ|)
        """
        mini = self.minimize()
        machine = Machine(mini)
        symbols = ordered(machine.alphabet)
        words = {machine.initial: ''}
        queue = deque([machine.initial])
        while queue:
            q = queue.popleft()
            for a in symbols:
                r = next(iter(machine.moves[(q, a)]))
                if r not in words:
                    words[r] = words[q] + a
                    queue.append(r)
        names = {q: (w if w else 'ε') for q, w in words.items()}
        delta = {
            (names[q], a): names[next(iter(machine.moves[(q, a)]))]
            for q in words
            for a in symbols
        }
        finals = {names[q] for q in words if q in machine.finals}
        return build_dfa(set(names.values()), symbols, delta, names[machine.initial], finals)

    def residuals(self) -> Dict[str, Any]:
        """Left quotients of the language indexed by their shortest representative word.

        Complexity: O(|Q|^2 |Σ|)
        """
        mini = self.minimize()
        machine = Machine(mini)
        symbols = ordered(machine.alphabet)
        words = {machine.initial: ''}
        queue = deque([machine.initial])
        while queue:
            q = queue.popleft()
            for a in symbols:
                r = next(iter(machine.moves[(q, a)]))
                if r not in words:
                    words[r] = words[q] + a
                    queue.append(r)
        return {(w if w else 'ε'): mini.left_quotient(w) for w in words.values()}

    def myhill_nerode_classes(self) -> Dict[str, Any]:
        """Alias of residuals: one quotient per Myhill-Nerode class.

        Complexity: O(|Q|^2 |Σ|)
        """
        return self.residuals()

    def _monoid_of(self, dfa, cls):
        machine = Machine(dfa)
        states = ordered(machine.states)
        index = {q: i for i, q in enumerate(states)}
        symbols = ordered(machine.alphabet)
        generators = {
            a: tuple(index[next(iter(machine.moves[(q, a)]))] for q in states)
            for a in symbols
        }
        return cls(states, symbols, generators)

    def transition_monoid(self) -> TransitionMonoid:
        """Transition monoid of the reduced complete DFA.

        Complexity: O(|M| |Q| |Σ|)
        """
        return self._monoid_of(self._reduced_dfa(), TransitionMonoid)

    def syntactic_monoid(self) -> SyntacticMonoid:
        """Syntactic monoid: transition monoid of the minimal complete DFA.

        Complexity: O(|M| |Q| |Σ|)
        """
        return self._monoid_of(self.minimize(), SyntacticMonoid)
