from collections import deque
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from ._core import fresh_state, ordered, render_dot

Production = Tuple[str, Tuple[str, ...]]


class Leaf:
    """Terminal leaf of a parse tree (an empty symbol stands for epsilon)."""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol

    def __str__(self) -> str:
        return self.symbol if self.symbol else 'ε'


class Node:
    """Internal node of a parse tree labelled by a variable."""

    def __init__(self, label: str, children: Optional[List[Any]] = None) -> None:
        self.label = label
        self.children = list(children or [])

    def __str__(self) -> str:
        if not self.children:
            return self.label
        return '%s(%s)' % (self.label, ' '.join(str(c) for c in self.children))


class ParseTree:
    """Derivation tree of a word in a grammar."""

    def __init__(self, root: Node) -> None:
        self.root = root

    def word(self) -> str:
        """Concatenation of the leaves. Complexity: O(n)."""
        out: List[str] = []

        def visit(node):
            if isinstance(node, Leaf):
                out.append(node.symbol)
            else:
                for child in node.children:
                    visit(child)

        visit(self.root)
        return ''.join(out)

    def depth(self) -> int:
        """Height of the tree. Complexity: O(n)."""

        def height(node):
            if isinstance(node, Leaf) or not node.children:
                return 0
            return 1 + max(height(c) for c in node.children)

        return height(self.root)

    def productions(self) -> List[Production]:
        """Productions used, in preorder. Complexity: O(n)."""
        out: List[Production] = []

        def visit(node):
            if isinstance(node, Leaf):
                return
            rhs = tuple(c.symbol if isinstance(c, Leaf) else c.label for c in node.children)
            out.append((node.label, tuple(s for s in rhs if s)))
            for child in node.children:
                visit(child)

        visit(self.root)
        return out

    def to_dot(self) -> str:
        """DOT description of the tree. Complexity: O(n)."""
        lines = ['digraph tree {', '  node [shape=plaintext];']
        counter = [0]

        def visit(node):
            ident = 'n%d' % counter[0]
            counter[0] += 1
            text = str(node) if isinstance(node, Leaf) else node.label
            text = text.replace('\\', '\\\\').replace('"', '\\"')
            lines.append('  %s [label="%s"];' % (ident, text))
            if isinstance(node, Node):
                for child in node.children:
                    lines.append('  %s -> %s;' % (ident, visit(child)))
            return ident

        visit(self.root)
        lines.append('}')
        return '\n'.join(lines)

    def to_svg(self) -> str:
        """SVG text of the tree (requires Graphviz)."""
        return render_dot(self.to_dot(), 'svg').decode('utf-8')

    def draw(self, path: str) -> None:
        """Write the tree to a file whose extension (svg, pdf, png, dot) gives the format."""
        extension = path.rsplit('.', 1)[-1].lower()
        if extension == 'dot':
            data = self.to_dot().encode('utf-8')
        else:
            data = render_dot(self.to_dot(), extension)
        with open(path, 'wb') as handle:
            handle.write(data)

    def __str__(self) -> str:
        return str(self.root)


class Grammar:
    """Immutable grammar (V, T, P, S)."""

    def __init__(
        self,
        variables: Iterable[str],
        terminals: Iterable[str],
        productions: Iterable[Production],
        start: str,
    ) -> None:
        object.__setattr__(self, 'variables', frozenset(variables))
        object.__setattr__(self, 'terminals', frozenset(terminals))
        object.__setattr__(
            self, 'productions', frozenset((lhs, tuple(rhs)) for lhs, rhs in productions)
        )
        object.__setattr__(self, 'start', start)
        self._validate()

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError('grammars are immutable')

    def _validate(self) -> None:
        if self.variables & self.terminals:
            raise ValueError('variables and terminals must be disjoint')
        if self.start not in self.variables:
            raise ValueError('the start symbol must be a variable')
        symbols = self.variables | self.terminals
        for lhs, rhs in self.productions:
            if lhs not in self.variables:
                raise ValueError('left-hand side must be a variable: %r' % (lhs,))
            for symbol in rhs:
                if symbol not in symbols:
                    raise ValueError('unknown symbol: %r' % (symbol,))

    def rules_for(self, variable: str) -> List[Production]:
        """Productions whose left-hand side is variable."""
        return [p for p in ordered(self.productions) if p[0] == variable]

    def to_text(self) -> str:
        """Textual form with one line per variable."""
        lines = []
        for variable in [self.start] + [v for v in ordered(self.variables) if v != self.start]:
            rules = self.rules_for(variable)
            if rules:
                bodies = [' '.join(rhs) if rhs else 'ε' for _, rhs in rules]
                lines.append('%s -> %s' % (variable, ' | '.join(bodies)))
        return '\n'.join(lines)

    def __str__(self) -> str:
        return self.to_text()

    def __repr__(self) -> str:
        return '%s(start=%r, %d productions)' % (
            type(self).__name__,
            self.start,
            len(self.productions),
        )

    def __eq__(self, other: object) -> bool:
        return (
            type(self) is type(other)
            and self.variables == other.variables
            and self.terminals == other.terminals
            and self.productions == other.productions
            and self.start == other.start
        )

    def __hash__(self) -> int:
        return hash((self.variables, self.terminals, self.productions, self.start))


class ContextFreeGrammar(Grammar):
    """Context-free grammar with derivations, parsing and parse trees."""

    @classmethod
    def from_text(cls, text: str, start: Optional[str] = None) -> 'ContextFreeGrammar':
        """Build a grammar from lines such as 'S -> aSb | ε'. Symbols are single characters."""
        rules: List[Tuple[str, List[str]]] = []
        for line in text.strip().splitlines():
            if not line.strip():
                continue
            left, right = line.split('->')
            for body in right.split('|'):
                body = ''.join(body.split())
                rules.append((left.strip(), [] if body in ('', 'ε') else list(body)))
        variables = {lhs for lhs, _ in rules}
        terminals = {s for _, rhs in rules for s in rhs if s not in variables}
        first = start if start is not None else rules[0][0]
        return cls(variables, terminals, [(l, tuple(r)) for l, r in rules], first)

    def nullable_variables(self) -> FrozenSet[str]:
        """Variables deriving the empty word. Complexity: O(|P|^2)."""
        nullable: Set[str] = set()
        changed = True
        while changed:
            changed = False
            for lhs, rhs in self.productions:
                if lhs not in nullable and all(s in nullable for s in rhs):
                    nullable.add(lhs)
                    changed = True
        return frozenset(nullable)

    def min_yield(self) -> Dict[str, float]:
        """Length of the shortest terminal word derived by each variable (inf if none)."""
        inf = float('inf')
        best = {v: inf for v in self.variables}
        changed = True
        while changed:
            changed = False
            for lhs, rhs in self.productions:
                total = sum(1 if s in self.terminals else best[s] for s in rhs)
                if total < best[lhs]:
                    best[lhs] = total
                    changed = True
        return best

    def _derivation(self, word: Iterable[str], leftmost: bool):
        target = tuple(word)
        best = self.min_yield()
        longest = max([len(rhs) for _, rhs in self.productions] + [1])
        cap = len(target) + longest * (len(self.variables) + 1)

        def weight(form):
            return sum(1 if s in self.terminals else best[s] for s in form)

        def viable(form):
            if weight(form) > len(target):
                return False
            if len(form) > cap:
                return False
            indices = range(len(form)) if leftmost else range(len(form) - 1, -1, -1)
            matched = []
            for i in indices:
                if form[i] in self.variables:
                    break
                matched.append(form[i])
            if leftmost:
                return tuple(matched) == target[: len(matched)]
            return tuple(reversed(matched)) == target[len(target) - len(matched):]

        start = (self.start,)
        if not viable(start):
            return None
        parents: Dict[Tuple[str, ...], Any] = {start: None}
        queue = deque([start])
        while queue:
            form = queue.popleft()
            if form == target:
                steps = []
                node = form
                while parents[node] is not None:
                    node, production = parents[node]
                    steps.append(production)
                steps.reverse()
                return steps
            positions = [i for i, s in enumerate(form) if s in self.variables]
            if not positions:
                continue
            index = positions[0] if leftmost else positions[-1]
            for production in self.rules_for(form[index]):
                new = form[:index] + production[1] + form[index + 1:]
                if new not in parents and viable(new):
                    parents[new] = (form, production)
                    queue.append(new)
        return None

    def leftmost_derivation(self, word: Iterable[str]) -> Optional[List[Tuple[str, ...]]]:
        """Sentential forms of a leftmost derivation of word, or None.

        The search is bounded: forms longer than |w| + max|rhs| (|V|+1) are discarded.
        """
        steps = self._derivation(word, True)
        if steps is None:
            return None
        form = (self.start,)
        forms = [form]
        for lhs, rhs in steps:
            index = next(i for i, s in enumerate(form) if s in self.variables)
            form = form[:index] + rhs + form[index + 1:]
            forms.append(form)
        return forms

    def rightmost_derivation(self, word: Iterable[str]) -> Optional[List[Tuple[str, ...]]]:
        """Sentential forms of a rightmost derivation of word, or None."""
        steps = self._derivation(word, False)
        if steps is None:
            return None
        form = (self.start,)
        forms = [form]
        for lhs, rhs in steps:
            index = max(i for i, s in enumerate(form) if s in self.variables)
            form = form[:index] + rhs + form[index + 1:]
            forms.append(form)
        return forms

    def derive(self, word: Iterable[str]) -> Optional[List[Tuple[str, ...]]]:
        """Alias of leftmost_derivation."""
        return self.leftmost_derivation(word)

    def generates(self, word: Iterable[str]) -> bool:
        """Test whether the grammar generates the word."""
        return self._derivation(word, True) is not None

    def parse(self, word: Iterable[str]) -> Optional[ParseTree]:
        """Parse tree of a leftmost derivation of word, or None."""
        steps = self._derivation(word, True)
        if steps is None:
            return None
        root = Node(self.start)
        frontier: List[Any] = [root]
        for lhs, rhs in steps:
            index = next(i for i, n in enumerate(frontier) if isinstance(n, Node))
            node = frontier[index]
            if rhs:
                children = [Node(s) if s in self.variables else Leaf(s) for s in rhs]
            else:
                children = [Leaf('')]
            node.children = children
            frontier[index: index + 1] = [c for c in children if not isinstance(c, Leaf) or c.symbol]
        return ParseTree(root)


class RegularGrammar(ContextFreeGrammar):
    """Right-linear or left-linear grammar convertible to an NFA."""

    def _validate(self) -> None:
        super()._validate()
        if not (self.is_right_linear() or self.is_left_linear()):
            raise ValueError('grammar is neither right-linear nor left-linear')

    def is_right_linear(self) -> bool:
        """Every variable occurs only in last position of a right-hand side."""
        return all(
            all(s in self.terminals for s in rhs[:-1]) for _, rhs in self.productions
        )

    def is_left_linear(self) -> bool:
        """Every variable occurs only in first position of a right-hand side."""
        return all(
            all(s in self.terminals for s in rhs[1:]) for _, rhs in self.productions
        )

    def _right_nfa(self):
        from ._core import build_nfa

        final = fresh_state(self.variables, 'F')
        states: Set[str] = set(self.variables) | {final}
        moves: Dict[Tuple[str, str], Set[str]] = {}
        for lhs, rhs in ordered(self.productions):
            symbols = list(rhs)
            target = final
            if symbols and symbols[-1] in self.variables:
                target = symbols.pop()
            if not symbols:
                moves.setdefault((lhs, ''), set()).add(target)
                continue
            current = lhs
            for position, terminal in enumerate(symbols):
                if position == len(symbols) - 1:
                    following = target
                else:
                    following = fresh_state(states, '_%d' % len(states))
                    states.add(following)
                moves.setdefault((current, terminal), set()).add(following)
                current = following
        return build_nfa(states, self.terminals, moves, self.start, {final})

    def to_nfa(self):
        """NFA recognizing the language of the grammar.

        Complexity: O(|P| * max|rhs|)
        """
        if self.is_right_linear():
            return self._right_nfa()
        mirrored = RegularGrammar(
            self.variables,
            self.terminals,
            [(lhs, tuple(reversed(rhs))) for lhs, rhs in self.productions],
            self.start,
        )
        return mirrored._right_nfa().reverse()

    def to_dfa(self):
        """Minimal DFA recognizing the language of the grammar."""
        return self.to_nfa().minimize()
