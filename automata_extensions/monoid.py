from collections import deque
from typing import Any, Dict, FrozenSet, Iterable, List, Tuple

Transformation = Tuple[int, ...]


class TransitionMonoid:
    """Monoid of the transformations of the states induced by words of a complete DFA."""

    def __init__(
        self,
        states: Iterable[Any],
        alphabet: Iterable[str],
        generators: Dict[str, Transformation],
    ) -> None:
        self.states = tuple(states)
        self.alphabet = tuple(sorted(alphabet))
        self.generators = dict(generators)
        self.identity: Transformation = tuple(range(len(self.states)))
        self.elements: Dict[Transformation, str] = {self.identity: ''}
        queue = deque([self.identity])
        while queue:
            f = queue.popleft()
            for a in self.alphabet:
                g = self.compose(f, self.generators[a])
                if g not in self.elements:
                    self.elements[g] = self.elements[f] + a
                    queue.append(g)

    @staticmethod
    def compose(f: Transformation, g: Transformation) -> Transformation:
        """Apply f then g. Complexity: O(n)."""
        return tuple(g[i] for i in f)

    def __len__(self) -> int:
        return len(self.elements)

    def transformation(self, word: Iterable[str]) -> Transformation:
        """Transformation induced by a word. Complexity: O(|w| n)."""
        f = self.identity
        for a in word:
            f = self.compose(f, self.generators[a])
        return f

    def representative(self, word: Iterable[str]) -> str:
        """Shortest word inducing the same transformation as word."""
        return self.elements[self.transformation(word)]

    def multiply(self, u: Iterable[str], v: Iterable[str]) -> str:
        """Representative of the product uv."""
        return self.representative(list(u) + list(v))

    def representatives(self) -> List[str]:
        """Representative words of all the elements, shortest first."""
        return sorted(self.elements.values(), key=lambda w: (len(w), w))

    def cayley_table(self) -> Dict[Tuple[str, str], str]:
        """Multiplication table on representatives. Complexity: O(|M|^2 n)."""
        words = self.representatives()
        return {(u, v): self.multiply(u, v) for u in words for v in words}

    def idempotents(self) -> FrozenSet[str]:
        """Representatives e such that ee = e."""
        return frozenset(w for w in self.elements.values() if self.multiply(w, w) == w)

    def is_commutative(self) -> bool:
        """Test uv = vu for all elements."""
        words = self.representatives()
        return all(self.multiply(u, v) == self.multiply(v, u) for u in words for v in words)

    def is_aperiodic(self) -> bool:
        """Test whether every element x satisfies x^n = x^(n+1) for some n."""
        bound = len(self.elements) + 1
        for word in self.elements.values():
            f = self.transformation(word)
            power = f
            for _ in range(bound):
                nxt = self.compose(power, f)
                if nxt == power:
                    break
                power = nxt
            else:
                return False
        return True


class SyntacticMonoid(TransitionMonoid):
    """Transition monoid of the minimal complete DFA of a language."""
