from typing import Dict, Iterable, Optional, Set, Tuple, Union

from automata.fa.nfa import NFA

from .._core import build_nfa, ordered
from ..regex import (
    Concat,
    Empty,
    Epsilon,
    Regex,
    Star,
    Symbol,
    Union as RegexUnion,
    parse,
)
from .base import ExtendedFA


class ExtendedNFA(ExtendedFA, NFA):
    """NFA of automata-lib extended with the algorithms of automata_extensions."""

    @classmethod
    def from_thompson(
        cls, regex: Union[str, Regex], alphabet: Optional[Iterable[str]] = None
    ) -> 'ExtendedNFA':
        """Thompson construction of an epsilon-NFA from a regular expression.

        Complexity: O(n) states and transitions for an expression of size n
        """
        expr = (parse(regex) if isinstance(regex, str) else regex).simplify()
        symbols = set(expr.symbols()) | set(alphabet or ())
        counter = [0]
        moves: Dict[Tuple[str, str], Set[str]] = {}

        def new_state() -> str:
            name = 'q%d' % counter[0]
            counter[0] += 1
            return name

        def link(source: str, symbol: str, target: str) -> None:
            moves.setdefault((source, symbol), set()).add(target)

        def build(node: Regex) -> Tuple[str, str]:
            start = new_state()
            end = new_state()
            if isinstance(node, Epsilon):
                link(start, '', end)
            elif isinstance(node, Symbol):
                link(start, node.value, end)
            elif isinstance(node, RegexUnion):
                for part in node.parts:
                    inner_start, inner_end = build(part)
                    link(start, '', inner_start)
                    link(inner_end, '', end)
            elif isinstance(node, Concat):
                current = start
                for part in node.parts:
                    inner_start, inner_end = build(part)
                    link(current, '', inner_start)
                    current = inner_end
                link(current, '', end)
            elif isinstance(node, Star):
                inner_start, inner_end = build(node.inner)
                link(start, '', inner_start)
                link(start, '', end)
                link(inner_end, '', inner_start)
                link(inner_end, '', end)
            return start, end

        initial, final = build(expr)
        states = {'q%d' % i for i in range(counter[0])}
        return build_nfa(states, ordered(symbols), moves, initial, {final})
