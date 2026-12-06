from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterable, Optional, Tuple

SPECIAL = set('|*+?()\\')


class Regex:
    """Base class of immutable regular expression syntax trees."""

    __slots__ = ()

    @staticmethod
    def parse(text: str) -> 'Regex':
        """Parse a regular expression. Complexity: O(n)."""
        return _Parser(text).parse()

    def nullable(self) -> bool:
        """Return True if the empty word belongs to the language. Complexity: O(n)."""
        raise NotImplementedError

    def derivative(self, symbol: str) -> 'Regex':
        """Brzozowski derivative with respect to a symbol. Complexity: O(n)."""
        raise NotImplementedError

    def derivative_word(self, word: Iterable[str]) -> 'Regex':
        """Brzozowski derivative with respect to a word. Complexity: O(|w| n)."""
        current = self
        for symbol in word:
            current = current.derivative(symbol)
        return current

    def symbols(self) -> FrozenSet[str]:
        """Return the symbols used in the expression. Complexity: O(n)."""
        raise NotImplementedError

    def simplify(self) -> 'Regex':
        """Return an equivalent simplified expression. Complexity: O(n log n)."""
        raise NotImplementedError

    def matches(self, word: Iterable[str]) -> bool:
        """Test membership of a word with derivatives. Complexity: O(|w| n)."""
        return self.derivative_word(word).nullable()

    def to_string(self, lib: bool = False) -> str:
        """Render the expression. With lib=True the syntax suits GNFA labels."""
        return _render(self.simplify(), 0, lib)

    def to_nfa(self, alphabet: Optional[Iterable[str]] = None):
        """Thompson construction. Complexity: O(n)."""
        from ..fa.nfa import ExtendedNFA

        return ExtendedNFA.from_thompson(self, alphabet)

    def to_dfa(self, alphabet: Optional[Iterable[str]] = None):
        """Brzozowski derivative automaton. Complexity: number of derivatives times |Σ| n."""
        from ..fa.dfa import ExtendedDFA

        return ExtendedDFA.from_derivatives(self, alphabet)

    def __str__(self) -> str:
        return self.to_string()

    def __or__(self, other: 'Regex') -> 'Regex':
        return union(self, other)

    def __add__(self, other: 'Regex') -> 'Regex':
        return concat(self, other)


@dataclass(frozen=True)
class Empty(Regex):
    def nullable(self):
        return False

    def derivative(self, symbol):
        return self

    def symbols(self):
        return frozenset()

    def simplify(self):
        return self


@dataclass(frozen=True)
class Epsilon(Regex):
    def nullable(self):
        return True

    def derivative(self, symbol):
        return EMPTY

    def symbols(self):
        return frozenset()

    def simplify(self):
        return self


@dataclass(frozen=True)
class Symbol(Regex):
    value: str

    def nullable(self):
        return False

    def derivative(self, symbol):
        return EPSILON if symbol == self.value else EMPTY

    def symbols(self):
        return frozenset({self.value})

    def simplify(self):
        return self


@dataclass(frozen=True)
class Union(Regex):
    parts: Tuple[Regex, ...]

    def nullable(self):
        return any(p.nullable() for p in self.parts)

    def derivative(self, symbol):
        return union(*(p.derivative(symbol) for p in self.parts))

    def symbols(self):
        return frozenset().union(*(p.symbols() for p in self.parts))

    def simplify(self):
        return union(*(p.simplify() for p in self.parts))


@dataclass(frozen=True)
class Concat(Regex):
    parts: Tuple[Regex, ...]

    def nullable(self):
        return all(p.nullable() for p in self.parts)

    def derivative(self, symbol):
        head, tail = self.parts[0], concat(*self.parts[1:])
        result = concat(head.derivative(symbol), tail)
        if head.nullable():
            result = union(result, tail.derivative(symbol))
        return result

    def symbols(self):
        return frozenset().union(*(p.symbols() for p in self.parts))

    def simplify(self):
        return concat(*(p.simplify() for p in self.parts))


@dataclass(frozen=True)
class Star(Regex):
    inner: Regex

    def nullable(self):
        return True

    def derivative(self, symbol):
        return concat(self.inner.derivative(symbol), self)

    def symbols(self):
        return self.inner.symbols()

    def simplify(self):
        return star(self.inner.simplify())


EMPTY = Empty()
EPSILON = Epsilon()


def union(*parts: Regex) -> Regex:
    """Smart union: flatten, remove duplicates and the empty set, sort."""
    flat = []
    for part in parts:
        if isinstance(part, Union):
            flat.extend(part.parts)
        elif not isinstance(part, Empty):
            flat.append(part)
    unique = sorted(set(flat), key=lambda r: _render(r, 0, False))
    if not unique:
        return EMPTY
    if len(unique) == 1:
        return unique[0]
    return Union(tuple(unique))


def concat(*parts: Regex) -> Regex:
    """Smart concatenation: flatten, remove epsilon, absorb the empty set."""
    flat = []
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
    """Smart Kleene star."""
    if isinstance(inner, (Empty, Epsilon)):
        return EPSILON
    if isinstance(inner, Star):
        return inner
    if isinstance(inner, Union) and EPSILON in inner.parts:
        rest = union(*(p for p in inner.parts if p != EPSILON))
        return star(rest)
    return Star(inner)


def _render(expr: Regex, context: int, lib: bool) -> str:
    if isinstance(expr, Empty):
        return '∅'
    if isinstance(expr, Epsilon):
        return '' if lib else 'ε'
    if isinstance(expr, Symbol):
        if expr.value in SPECIAL:
            return '\\' + expr.value
        return expr.value
    if isinstance(expr, Star):
        inner = _render(expr.inner, 2, lib)
        if isinstance(expr.inner, Symbol):
            return inner + '*'
        return '(' + _render(expr.inner, 0, lib) + ')*'
    if isinstance(expr, Concat):
        text = ''.join(_render(p, 1, lib) for p in expr.parts)
        return '(' + text + ')' if context > 1 else text
    if lib and EPSILON in expr.parts:
        rest = union(*(p for p in expr.parts if p != EPSILON))
        if isinstance(rest, Symbol):
            return _render(rest, 2, lib) + '?'
        return '(' + _render(rest, 0, lib) + ')?'
    text = '|'.join(_render(p, 0, lib) for p in expr.parts)
    return '(' + text + ')' if context > 0 else text


class _Parser:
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
            raise ValueError('unexpected character at position %d' % self.position)
        return result

    def parse_union(self) -> Regex:
        parts = [self.parse_concat()]
        while self.peek() == '|':
            self.position += 1
            parts.append(self.parse_concat())
        return union(*parts)

    def parse_concat(self) -> Regex:
        parts = []
        while self.peek() is not None and self.peek() not in '|)':
            parts.append(self.parse_postfix())
        return concat(*parts)

    def parse_postfix(self) -> Regex:
        atom = self.parse_atom()
        while self.peek() in ('*', '+', '?'):
            operator = self.peek()
            self.position += 1
            if operator == '*':
                atom = star(atom)
            elif operator == '+':
                atom = concat(atom, star(atom))
            else:
                atom = union(atom, EPSILON)
        return atom

    def parse_atom(self) -> Regex:
        char = self.peek()
        if char == '(':
            self.position += 1
            if self.peek() == ')':
                self.position += 1
                return EPSILON
            inner = self.parse_union()
            if self.peek() != ')':
                raise ValueError('missing closing parenthesis')
            self.position += 1
            return inner
        if char == '\\':
            self.position += 1
            if self.peek() is None:
                raise ValueError('dangling escape')
            char = self.peek()
            self.position += 1
            return Symbol(char)
        if char in ('*', '+', '?'):
            raise ValueError('nothing to repeat at position %d' % self.position)
        self.position += 1
        if char == 'ε':
            return EPSILON
        if char == '∅':
            return EMPTY
        return Symbol(char)


def parse(text: str) -> Regex:
    """Parse a regular expression. Complexity: O(n)."""
    return Regex.parse(text)


def label_of(expr: Regex) -> Optional[str]:
    """Return the GNFA label of an expression, None for the empty set."""
    expr = expr.simplify()
    if isinstance(expr, Empty):
        return None
    return expr.to_string(lib=True)
