from collections import deque
from typing import Iterable, Optional, Union

from automata.fa.dfa import DFA

from .._core import build_dfa, ordered
from ..regex import Regex, parse
from .base import ExtendedFA


class ExtendedDFA(ExtendedFA, DFA):
    """DFA of automata-lib extended with the algorithms of automata_extensions."""

    @classmethod
    def from_derivatives(
        cls, regex: Union[str, Regex], alphabet: Optional[Iterable[str]] = None
    ) -> 'ExtendedDFA':
        """Complete DFA whose states are the Brzozowski derivatives of the expression.

        Complexity: number of derivatives times |Σ| times the size of the expression
        """
        expr = (parse(regex) if isinstance(regex, str) else regex).simplify()
        symbols = ordered(expr.symbols() | frozenset(alphabet or ()))
        names = {expr: str(expr)}
        delta = {}
        queue = deque([expr])
        seen = {expr}
        while queue:
            current = queue.popleft()
            for a in symbols:
                target = current.derivative(a).simplify()
                if target not in names:
                    names[target] = str(target)
                delta[(names[current], a)] = names[target]
                if target not in seen:
                    seen.add(target)
                    queue.append(target)
        finals = {names[e] for e in seen if e.nullable()}
        return build_dfa(set(names[e] for e in seen), symbols, delta, names[expr], finals)
