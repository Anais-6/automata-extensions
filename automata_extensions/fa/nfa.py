"""NFA d'automata-lib étendu avec les algorithmes du projet."""

from typing import Dict, Iterable, Optional, Set, Tuple, Union

from automata.fa.nfa import NFA

from ..regex import Concat, Empty, Epsilon, Regex, Star, Symbol
from ..regex import Union as RegexUnion
from ..regex import parse
from .base import ExtendedFA


class ExtendedNFA(ExtendedFA, NFA):
    """NFA d'automata-lib étendu avec les algorithmes de automata_extensions."""

    @classmethod
    def from_thompson(
        cls,
        regex: Union[str, Regex],
        alphabet: Optional[Iterable[str]] = None,
    ) -> "ExtendedNFA":
        """Construire l'ε-NFA de Thompson d'une expression (n°51).

        Chaque nœud de l'expression devient un fragment à un état d'entrée
        et un état de sortie, tous deux neufs :

        - ``ε`` et une lettre a : entrée -ε→ sortie, entrée -a→ sortie ;
          ``∅`` : aucun lien ;
        - union : entrée -ε→ entrée de chaque terme, sortie de chaque
          terme -ε→ sortie ;
        - concaténation : sortie d'un facteur -ε→ entrée du suivant ;
        - étoile : entrée -ε→ entrée de l'opérande et -ε→ sortie, sortie
          de l'opérande -ε→ son entrée et -ε→ sortie.

        L'automate obtenu a exactement 2 états par nœud de l'arbre, un
        seul état final, aucune transition entrante vers l'état initial,
        aucune sortante depuis l'état final, et au plus deux transitions
        sortantes par état. Les états sont nommés ``q0``, ``q1``...

        Parameters
        ----------
        regex : expression (texte ou arbre).
        alphabet : lettres supplémentaires de l'alphabet.

        Returns
        -------
        ExtendedNFA
            ε-NFA de même langage que l'expression.

        Complexity
        ----------
        O(n) états et transitions pour une expression de n nœuds.

        References
        ----------
        K. Thompson, Regular expression search algorithm, CACM 11(6),
        1968.
        """
        expr = parse(regex) if isinstance(regex, str) else regex
        symbols = set(expr.symbols()) | set(alphabet or ())
        count = [0]
        moves: Dict[Tuple[str, str], Set[str]] = {}

        def fresh() -> str:
            name = "q%d" % count[0]
            count[0] += 1
            return name

        def link(source: str, label: str, target: str) -> None:
            moves.setdefault((source, label), set()).add(target)

        def build(node: Regex) -> Tuple[str, str]:
            start, end = fresh(), fresh()
            if isinstance(node, Epsilon):
                link(start, "", end)
            elif isinstance(node, Symbol):
                link(start, node.value, end)
            elif isinstance(node, RegexUnion):
                for part in node.parts:
                    inner_start, inner_end = build(part)
                    link(start, "", inner_start)
                    link(inner_end, "", end)
            elif isinstance(node, Concat):
                current = start
                for part in node.parts:
                    inner_start, inner_end = build(part)
                    link(current, "", inner_start)
                    current = inner_end
                link(current, "", end)
            elif isinstance(node, Star):
                inner_start, inner_end = build(node.inner)
                link(start, "", inner_start)
                link(start, "", end)
                link(inner_end, "", inner_start)
                link(inner_end, "", end)
            elif not isinstance(node, Empty):
                raise TypeError("expression inconnue : %r" % (node,))
            return start, end

        initial, final = build(expr)
        states = {"q%d" % i for i in range(count[0])}
        table: Dict[str, Dict[str, Set[str]]] = {q: {} for q in states}
        for (source, label), targets in moves.items():
            table[source][label] = set(targets)
        return cls(
            states=states,
            input_symbols=symbols,
            transitions=table,
            initial_state=initial,
            final_states={final},
        )
