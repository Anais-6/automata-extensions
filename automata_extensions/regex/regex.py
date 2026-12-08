"""Expressions rationnelles et dérivées de Brzozowski (n°49).

Une expression est un arbre immuable (``Empty``, ``Epsilon``, ``Symbol``,
``Union``, ``Concat``, ``Star``). Les fonctions ``union``, ``concat`` et
``star`` sont des constructeurs « intelligents » : ils appliquent les
simplifications d'associativité, de commutativité et d'idempotence de
l'union, ainsi que ∅·r = ∅, ε·r = r, ∅* = ε* = ε et (r*)* = r*. Ces
règles garantissent que l'ensemble des dérivées d'une expression est fini
(théorème de Brzozowski), ce qui rend possible l'automate des dérivées.

Syntaxe reconnue par ``parse`` : ``|`` (union), juxtaposition
(concaténation), ``*``, ``+`` (une fois ou plus), ``?`` (option), ``()``,
``ε`` (mot vide), ``∅`` (langage vide) et ``\\`` pour échapper un
caractère spécial.
"""

from collections import deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

SPECIAL = set("|*+?()\\")


class Regex:
    """Classe de base des expressions rationnelles (arbres immuables)."""

    __slots__ = ()

    @staticmethod
    def parse(text: str) -> "Regex":
        """Analyser une expression rationnelle.

        Returns
        -------
        Regex
            L'arbre de l'expression, déjà normalisé. Un texte vide ou
            blanc donne ε.

        Complexity
        ----------
        O(n log n) pour un texte de n caractères (tri des unions).

        Raises
        ------
        ValueError
            Parenthèse non fermée ou en trop, opérateur sans opérande,
            échappement final.
        """
        return _Parser(text).parse()

    def nullable(self) -> bool:
        """Dire si le mot vide appartient au langage : ν(r) = ε ∈ L(r).

        Returns
        -------
        bool

        Complexity
        ----------
        O(n) pour une expression de n nœuds.
        """
        raise NotImplementedError

    def derivative(self, symbol: str) -> "Regex":
        """Dérivée de Brzozowski par une lettre (n°49).

        ∂ₐ(r) dénote le langage {w : a·w ∈ L(r)}. Elle se calcule
        récursivement :

        - ∂ₐ(∅) = ∂ₐ(ε) = ∅ ; ∂ₐ(b) = ε si a = b, ∅ sinon ;
        - ∂ₐ(r | s) = ∂ₐ(r) | ∂ₐ(s) ;
        - ∂ₐ(r s) = ∂ₐ(r) s | ∂ₐ(s) si ε ∈ L(r), ∂ₐ(r) s sinon ;
        - ∂ₐ(r*) = ∂ₐ(r) r*.

        Returns
        -------
        Regex
            Expression normalisée du langage {w : symbol·w ∈ L(self)}.

        Complexity
        ----------
        O(n²) au pire pour une expression de n nœuds (la taille du
        résultat peut dépasser n, mais reste bornée par la normalisation).

        References
        ----------
        J. A. Brzozowski, Derivatives of regular expressions, JACM 11(4),
        1964.
        """
        raise NotImplementedError

    def derivative_word(self, word: Iterable[str]) -> "Regex":
        """Dérivée par un mot : ∂ₐ₁…ₐₖ(r) = ∂ₐₖ(…∂ₐ₁(r)…).

        Returns
        -------
        Regex
            Expression du langage {w : word·w ∈ L(self)} ; le mot vide
            donne l'expression elle-même.

        Complexity
        ----------
        O(|word| · n²).

        References
        ----------
        J. A. Brzozowski, 1964.
        """
        current = self
        for symbol in word:
            current = current.derivative(symbol)
        return current

    def matches(self, word: Iterable[str]) -> bool:
        """Tester l'appartenance d'un mot : w ∈ L(r) ⇔ ν(∂_w(r)).

        Returns
        -------
        bool

        Complexity
        ----------
        O(|word| · n²).

        References
        ----------
        J. A. Brzozowski, 1964.
        """
        return self.derivative_word(word).nullable()

    def derivative_closure(
        self, alphabet: Optional[Iterable[str]] = None
    ) -> Dict["Regex", Dict[str, "Regex"]]:
        """Calculer toutes les dérivées de l'expression (n°49).

        Parcours en largeur à partir de l'expression normalisée, en
        dérivant par chaque lettre de l'alphabet jusqu'à stabilisation.

        Parameters
        ----------
        alphabet : lettres supplémentaires à prendre en compte (celles de
            l'expression le sont toujours).

        Returns
        -------
        dict
            ``table[r][a] = ∂ₐ(r)`` pour chaque dérivée r trouvée ; la
            première clé est l'expression normalisée, les suivantes sont
            dans l'ordre de découverte.

        Complexity
        ----------
        O(d · |Σ| · n²) pour d dérivées distinctes ; d est fini (théorème
        de Brzozowski), au plus exponentiel en n.

        References
        ----------
        J. A. Brzozowski, 1964 ; Owens, Reppy & Turon, Regular-expression
        derivatives re-examined, JFP 2009.
        """
        start = self.simplify()
        symbols = sorted(start.symbols() | frozenset(alphabet or ()))
        table: Dict[Regex, Dict[str, Regex]] = {}
        queue = deque([start])
        seen = {start}
        while queue:
            current = queue.popleft()
            row = {}
            for symbol in symbols:
                target = current.derivative(symbol)
                row[symbol] = target
                if target not in seen:
                    seen.add(target)
                    queue.append(target)
            table[current] = row
        return table

    def symbols(self) -> FrozenSet[str]:
        """Ensemble des lettres qui apparaissent dans l'expression.

        Returns
        -------
        frozenset of str

        Complexity
        ----------
        O(n).
        """
        raise NotImplementedError

    def size(self) -> int:
        """Nombre de nœuds de l'arbre de l'expression.

        Returns
        -------
        int

        Complexity
        ----------
        O(n).
        """
        raise NotImplementedError

    def simplify(self) -> "Regex":
        """Renormaliser l'expression avec les constructeurs intelligents.

        Returns
        -------
        Regex
            Expression de même langage ; idempotent.

        Complexity
        ----------
        O(n log n).
        """
        raise NotImplementedError

    def to_string(self, lib: bool = False) -> str:
        """Écrire l'expression.

        Parameters
        ----------
        lib : produire la syntaxe des étiquettes de GNFA d'automata-lib
            (ε devient le texte vide, l'union avec ε devient ``?``).

        Returns
        -------
        str

        Complexity
        ----------
        O(n log n).
        """
        return _render(self.simplify(), 0, lib)

    def to_nfa(self, alphabet: Optional[Iterable[str]] = None):
        """Construire l'ε-NFA de Thompson de l'expression (n°51).

        Returns
        -------
        ExtendedNFA

        Complexity
        ----------
        O(n).
        """
        from ..fa.nfa import ExtendedNFA

        return ExtendedNFA.from_thompson(self, alphabet)

    def to_dfa(self, alphabet: Optional[Iterable[str]] = None):
        """Construire l'automate des dérivées de l'expression (n°49).

        Returns
        -------
        ExtendedDFA
            DFA complet dont les états sont les dérivées.

        Complexity
        ----------
        O(d · |Σ| · n²) pour d dérivées.
        """
        from ..fa.dfa import ExtendedDFA

        return ExtendedDFA.from_derivatives(self, alphabet)

    def __str__(self) -> str:
        return self.to_string()

    def __or__(self, other: "Regex") -> "Regex":
        return union(self, other)

    def __add__(self, other: "Regex") -> "Regex":
        return concat(self, other)


@dataclass(frozen=True)
class Empty(Regex):
    """Le langage vide ∅."""

    def nullable(self):
        return False

    def derivative(self, symbol):
        return self

    def symbols(self):
        return frozenset()

    def size(self):
        return 1

    def simplify(self):
        return self


@dataclass(frozen=True)
class Epsilon(Regex):
    """Le langage {ε}."""

    def nullable(self):
        return True

    def derivative(self, symbol):
        return EMPTY

    def symbols(self):
        return frozenset()

    def size(self):
        return 1

    def simplify(self):
        return self


@dataclass(frozen=True)
class Symbol(Regex):
    """Une lettre."""

    value: str

    def nullable(self):
        return False

    def derivative(self, symbol):
        return EPSILON if symbol == self.value else EMPTY

    def symbols(self):
        return frozenset({self.value})

    def size(self):
        return 1

    def simplify(self):
        return self


@dataclass(frozen=True)
class Union(Regex):
    """Union d'au moins deux expressions."""

    parts: Tuple[Regex, ...]

    def nullable(self):
        return any(part.nullable() for part in self.parts)

    def derivative(self, symbol):
        return union(*(part.derivative(symbol) for part in self.parts))

    def symbols(self):
        return frozenset().union(*(part.symbols() for part in self.parts))

    def size(self):
        return 1 + sum(part.size() for part in self.parts)

    def simplify(self):
        return union(*(part.simplify() for part in self.parts))


@dataclass(frozen=True)
class Concat(Regex):
    """Concaténation d'au moins deux expressions."""

    parts: Tuple[Regex, ...]

    def nullable(self):
        return all(part.nullable() for part in self.parts)

    def derivative(self, symbol):
        head, tail = self.parts[0], concat(*self.parts[1:])
        result = concat(head.derivative(symbol), tail)
        if head.nullable():
            result = union(result, tail.derivative(symbol))
        return result

    def symbols(self):
        return frozenset().union(*(part.symbols() for part in self.parts))

    def size(self):
        return 1 + sum(part.size() for part in self.parts)

    def simplify(self):
        return concat(*(part.simplify() for part in self.parts))


@dataclass(frozen=True)
class Star(Regex):
    """Étoile de Kleene."""

    inner: Regex

    def nullable(self):
        return True

    def derivative(self, symbol):
        return concat(self.inner.derivative(symbol), self)

    def symbols(self):
        return self.inner.symbols()

    def size(self):
        return 1 + self.inner.size()

    def simplify(self):
        return star(self.inner.simplify())


EMPTY = Empty()
EPSILON = Epsilon()


def _order(expr: Regex) -> Tuple[str, str]:
    """Clé de tri déterministe des termes d'une union."""
    return (_render(expr, 0, False), repr(expr))


def union(*parts: Regex) -> Regex:
    """Union normalisée : aplatie, sans doublon ni ∅, triée.

    Returns
    -------
    Regex
        ∅ si aucun terme ne reste, le terme restant s'il est seul, sinon
        une ``Union`` dont les termes sont triés (ordre déterministe).

    Complexity
    ----------
    O(k log k) pour k termes.
    """
    flat: List[Regex] = []
    for part in parts:
        if isinstance(part, Union):
            flat.extend(part.parts)
        elif not isinstance(part, Empty):
            flat.append(part)
    unique = sorted(set(flat), key=_order)
    if not unique:
        return EMPTY
    if len(unique) == 1:
        return unique[0]
    return Union(tuple(unique))


def concat(*parts: Regex) -> Regex:
    """Concaténation normalisée : aplatie, sans ε, absorbée par ∅.

    Returns
    -------
    Regex
        ∅ si un facteur est ∅, ε si aucun facteur ne reste, le facteur
        restant s'il est seul, sinon une ``Concat``.

    Complexity
    ----------
    O(k) pour k facteurs.
    """
    flat: List[Regex] = []
    for part in parts:
        if isinstance(part, Concat):
            flat.extend(part.parts)
        elif isinstance(part, Empty):
            return EMPTY
        elif not isinstance(part, Epsilon):
            flat.append(part)
    if not flat:
        return EPSILON
    if len(flat) == 1:
        return flat[0]
    return Concat(tuple(flat))


def star(inner: Regex) -> Regex:
    """Étoile normalisée : ∅* = ε* = ε, (r*)* = r*, (r | ε)* = r*.

    Returns
    -------
    Regex

    Complexity
    ----------
    O(k) pour une union de k termes.
    """
    if isinstance(inner, (Empty, Epsilon)):
        return EPSILON
    if isinstance(inner, Star):
        return inner
    if isinstance(inner, Union) and EPSILON in inner.parts:
        return star(union(*(p for p in inner.parts if p != EPSILON)))
    return Star(inner)


def _render(expr: Regex, context: int, lib: bool) -> str:
    """Écrire ``expr`` ; ``context`` vaut 0 (racine ou union), 1 (facteur)
    ou 2 (opérande d'étoile)."""
    if isinstance(expr, Empty):
        return "∅"
    if isinstance(expr, Epsilon):
        return "" if lib else "ε"
    if isinstance(expr, Symbol):
        if expr.value in SPECIAL:
            return "\\" + expr.value
        return expr.value
    if isinstance(expr, Star):
        if isinstance(expr.inner, Symbol):
            return _render(expr.inner, 2, lib) + "*"
        return "(" + _render(expr.inner, 0, lib) + ")*"
    if isinstance(expr, Concat):
        text = "".join(_render(part, 1, lib) for part in expr.parts)
        return "(" + text + ")" if context > 1 else text
    if lib and EPSILON in expr.parts:
        rest = union(*(part for part in expr.parts if part != EPSILON))
        if isinstance(rest, Symbol):
            return _render(rest, 2, lib) + "?"
        return "(" + _render(rest, 0, lib) + ")?"
    text = "|".join(_render(part, 0, lib) for part in expr.parts)
    return "(" + text + ")" if context > 0 else text


class _Parser:
    """Analyseur par descente récursive : union > concaténation > postfixe."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.position = 0

    def peek(self) -> Optional[str]:
        if self.position < len(self.text):
            return self.text[self.position]
        return None

    def parse(self) -> Regex:
        if not self.text.strip():
            return EPSILON
        result = self.parse_union()
        if self.peek() is not None:
            raise ValueError("unexpected character at position %d" % self.position)
        return result

    def parse_union(self) -> Regex:
        parts = [self.parse_concat()]
        while self.peek() == "|":
            self.position += 1
            parts.append(self.parse_concat())
        return union(*parts)

    def parse_concat(self) -> Regex:
        parts = []
        while self.peek() is not None and self.peek() not in "|)":
            parts.append(self.parse_postfix())
        return concat(*parts)

    def parse_postfix(self) -> Regex:
        atom = self.parse_atom()
        while self.peek() in ("*", "+", "?"):
            operator = self.peek()
            self.position += 1
            if operator == "*":
                atom = star(atom)
            elif operator == "+":
                atom = concat(atom, star(atom))
            else:
                atom = union(atom, EPSILON)
        return atom

    def parse_atom(self) -> Regex:
        char = self.peek()
        if char == "(":
            self.position += 1
            if self.peek() == ")":
                self.position += 1
                return EPSILON
            inner = self.parse_union()
            if self.peek() != ")":
                raise ValueError("missing closing parenthesis")
            self.position += 1
            return inner
        if char == "\\":
            self.position += 1
            if self.peek() is None:
                raise ValueError("dangling escape")
            char = self.peek()
            self.position += 1
            return Symbol(char)
        if char in ("*", "+", "?"):
            raise ValueError("nothing to repeat at position %d" % self.position)
        self.position += 1
        if char == "ε":
            return EPSILON
        if char == "∅":
            return EMPTY
        return Symbol(char)


def parse(text: str) -> Regex:
    """Analyser une expression rationnelle (voir ``Regex.parse``)."""
    return Regex.parse(text)


def label_of(expr: Regex) -> Optional[str]:
    """Étiquette de GNFA d'une expression, ``None`` pour le langage vide.

    Returns
    -------
    str or None

    Complexity
    ----------
    O(n log n).
    """
    expr = expr.simplify()
    if isinstance(expr, Empty):
        return None
    return expr.to_string(lib=True)
