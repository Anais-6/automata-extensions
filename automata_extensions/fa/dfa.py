"""DFA d'automata-lib étendu avec les algorithmes du projet."""

from typing import Dict, Iterable, Optional, Union

from automata.fa.dfa import DFA

from ..regex import Regex, parse
from .base import ExtendedFA


class ExtendedDFA(ExtendedFA, DFA):
    """DFA d'automata-lib étendu avec les algorithmes de automata_extensions."""

    @classmethod
    def from_derivatives(
        cls,
        regex: Union[str, Regex],
        alphabet: Optional[Iterable[str]] = None,
    ) -> "ExtendedDFA":
        """Construire l'automate des dérivées de Brzozowski (n°49).

        Les états sont les dérivées de l'expression (à ACI près pour
        l'union) ; l'état initial est l'expression elle-même, la
        transition de r par a mène à ∂ₐ(r), et r est final si ε ∈ L(r).
        Les états sont nommés par l'écriture de la dérivée. L'automate est
        complet : la dérivée ∅ sert de puits.

        Parameters
        ----------
        regex : expression (texte ou arbre).
        alphabet : lettres supplémentaires de l'alphabet (celles de
            l'expression y sont toujours).

        Returns
        -------
        ExtendedDFA
            DFA complet, accessible, de même langage que l'expression.

        Complexity
        ----------
        O(d · |Σ| · n²) pour d dérivées distinctes d'une expression de n
        nœuds.

        References
        ----------
        J. A. Brzozowski, Derivatives of regular expressions, JACM 11(4),
        1964.
        """
        expr = parse(regex) if isinstance(regex, str) else regex
        closure = expr.derivative_closure(alphabet)
        symbols = set(next(iter(closure.values())))
        names: Dict[Regex, str] = {}
        for node in closure:
            name = str(node)
            while name in names.values():
                name += "'"
            names[node] = name
        table = {
            names[node]: {a: names[target] for a, target in row.items()}
            for node, row in closure.items()
        }
        return cls(
            states=set(table),
            input_symbols=symbols,
            transitions=table,
            initial_state=names[next(iter(closure))],
            final_states={names[n] for n in closure if n.nullable()},
        )
