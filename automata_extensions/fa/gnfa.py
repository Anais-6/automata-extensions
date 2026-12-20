from typing import Iterable, Optional, Union

from automata.fa.gnfa import GNFA

from ..regex import Regex, label_of, parse
from .base import ExtendedFA


class ExtendedGNFA(ExtendedFA, GNFA):
    """GNFA of automata-lib extended with the algorithms of automata_extensions."""

    @classmethod
    def from_regex(
        cls, regex: Union[str, Regex], alphabet: Optional[Iterable[str]] = None
    ) -> 'ExtendedGNFA':
        """GNFA with a single transition labelled by the expression.

        Complexity: O(n)
        """
        expr = (parse(regex) if isinstance(regex, str) else regex).simplify()
        symbols = set(expr.symbols()) | set(alphabet or ())
        return cls(
            states={'start', 'accept'},
            input_symbols=symbols,
            transitions={'start': {'accept': label_of(expr)}},
            initial_state='start',
            final_state='accept',
        )
