from collections import deque
from typing import Any, Dict, FrozenSet, Iterable, List, Set, Tuple

from automata.fa.dfa import DFA
from automata.fa.gnfa import GNFA
from automata.fa.nfa import NFA

EPSILON = ''


def ordered(items: Iterable[Any]) -> List[Any]:
    """Return the items sorted in a deterministic way. Complexity: O(n log n)."""
    return sorted(items, key=repr)


def state_name(value: Any) -> str:
    """Return a readable string name for a state or a set of states."""
    if isinstance(value, (set, frozenset)):
        if not value:
            return '∅'
        return '{' + ','.join(sorted(state_name(v) for v in value)) + '}'
    if isinstance(value, tuple):
        return '(' + ','.join(state_name(v) for v in value) + ')'
    return str(value)


def fresh_state(existing: Iterable[Any], base: str) -> str:
    """Return a state name that does not belong to existing."""
    taken = set(existing)
    candidate = base
    while candidate in taken:
        candidate += "'"
    return candidate


class Machine:
    """Normalized read-only view of a DFA, NFA or GNFA as a labelled graph."""

    def __init__(self, fa: Any) -> None:
        if isinstance(fa, GNFA):
            self.kind = 'gnfa'
            self.initial = fa.initial_state
            self.finals = frozenset({fa.final_state})
            raw = [
                (q, label, r)
                for q, row in fa.transitions.items()
                for r, label in row.items()
                if label is not None
            ]
        elif isinstance(fa, NFA):
            self.kind = 'nfa'
            self.initial = fa.initial_state
            self.finals = frozenset(fa.final_states)
            raw = [
                (q, a, r)
                for q, row in fa.transitions.items()
                for a, targets in row.items()
                for r in targets
            ]
        elif isinstance(fa, DFA):
            self.kind = 'dfa'
            self.initial = fa.initial_state
            self.finals = frozenset(fa.final_states)
            raw = [
                (q, a, r)
                for q, row in fa.transitions.items()
                for a, r in row.items()
            ]
        else:
            raise TypeError('unsupported automaton type: ' + type(fa).__name__)
        self.states = frozenset(fa.states)
        self.alphabet = frozenset(fa.input_symbols)
        self.edges = tuple(sorted(set(raw), key=repr))
        self.succ: Dict[Any, Set[Any]] = {q: set() for q in self.states}
        self.pred: Dict[Any, Set[Any]] = {q: set() for q in self.states}
        self.moves: Dict[Tuple[Any, Any], Set[Any]] = {}
        for q, a, r in self.edges:
            self.succ[q].add(r)
            self.pred[r].add(q)
            self.moves.setdefault((q, a), set()).add(r)


def forward_reach(machine: Machine, sources: Iterable[Any]) -> FrozenSet[Any]:
    """Breadth-first set of states reachable from sources. Complexity: O(|Q|+|E|)."""
    seen = set()
    queue = deque()
    for source in sources:
        if source not in seen:
            seen.add(source)
            queue.append(source)
    while queue:
        q = queue.popleft()
        for r in machine.succ[q]:
            if r not in seen:
                seen.add(r)
                queue.append(r)
    return frozenset(seen)


def backward_reach(machine: Machine, targets: Iterable[Any]) -> FrozenSet[Any]:
    """Breadth-first set of states from which targets are reachable. Complexity: O(|Q|+|E|)."""
    seen = set()
    queue = deque()
    for target in targets:
        if target not in seen:
            seen.add(target)
            queue.append(target)
    while queue:
        q = queue.popleft()
        for p in machine.pred[q]:
            if p not in seen:
                seen.add(p)
                queue.append(p)
    return frozenset(seen)


def closure(machine: Machine, subset: Iterable[Any]) -> FrozenSet[Any]:
    """Epsilon-closure of a set of states. Complexity: O(|Q|+|E|)."""
    seen = set(subset)
    stack = list(seen)
    while stack:
        q = stack.pop()
        for r in machine.moves.get((q, EPSILON), ()):
            if r not in seen:
                seen.add(r)
                stack.append(r)
    return frozenset(seen)


def step(machine: Machine, subset: Iterable[Any], symbol: Any) -> FrozenSet[Any]:
    """Epsilon-closed set of states reached from subset by reading symbol."""
    result = set()
    for q in subset:
        result.update(machine.moves.get((q, symbol), ()))
    return closure(machine, result)


def moore_partition(machine: Machine) -> FrozenSet[FrozenSet[Any]]:
    """Stable partition of a complete DFA by Moore refinement. Complexity: O(|Q|^2 |Σ|)."""
    symbols = ordered(machine.alphabet)
    states = ordered(machine.states)
    block = {q: int(q in machine.finals) for q in states}
    count = len(set(block.values()))
    while True:
        signature = {
            q: (
                block[q],
                tuple(block[next(iter(machine.moves[(q, a)]))] for a in symbols),
            )
            for q in states
        }
        ids: Dict[Any, int] = {}
        new_block = {q: ids.setdefault(signature[q], len(ids)) for q in states}
        if len(ids) == count:
            break
        block = new_block
        count = len(ids)
    groups: Dict[int, Set[Any]] = {}
    for q in states:
        groups.setdefault(new_block[q], set()).add(q)
    return frozenset(frozenset(g) for g in groups.values())


def build_dfa(states, alphabet, delta, initial, finals):
    """Build an ExtendedDFA from a mapping (state, symbol) -> state."""
    from .fa.dfa import ExtendedDFA

    states = set(states)
    transitions: Dict[Any, Dict[Any, Any]] = {q: {} for q in states}
    for (q, a), r in delta.items():
        transitions[q][a] = r
    complete = all(a in transitions[q] for q in states for a in alphabet)
    extra = {} if complete else {'allow_partial': True}
    return ExtendedDFA(
        states=states,
        input_symbols=set(alphabet),
        transitions=transitions,
        initial_state=initial,
        final_states=set(finals),
        **extra
    )


def build_nfa(states, alphabet, moves, initial, finals):
    """Build an ExtendedNFA from a mapping (state, symbol) -> set of states."""
    from .fa.nfa import ExtendedNFA

    states = set(states)
    transitions: Dict[Any, Dict[Any, Set[Any]]] = {q: {} for q in states}
    for (q, a), targets in moves.items():
        if targets:
            transitions[q][a] = set(targets)
    return ExtendedNFA(
        states=states,
        input_symbols=set(alphabet),
        transitions=transitions,
        initial_state=initial,
        final_states=set(finals),
    )


def build_gnfa(states, alphabet, labels, initial, final):
    """Build an ExtendedGNFA from a mapping (state, state) -> regex string or None."""
    from .fa.gnfa import ExtendedGNFA

    states = set(states)
    transitions = {}
    for q in states:
        if q == final:
            continue
        transitions[q] = {r: labels.get((q, r)) for r in states if r != initial}
    return ExtendedGNFA(
        states=states,
        input_symbols=set(alphabet),
        transitions=transitions,
        initial_state=initial,
        final_state=final,
    )


def rebuild(machine, states, edges, initial=None, finals=None):
    """Rebuild an automaton of the same kind as machine from states and edges."""
    states = frozenset(states)
    initial = machine.initial if initial is None else initial
    finals = machine.finals if finals is None else finals
    finals = frozenset(finals) & states
    if machine.kind == 'dfa':
        delta = {(q, a): r for q, a, r in edges}
        return build_dfa(states, machine.alphabet, delta, initial, finals)
    if machine.kind == 'nfa':
        moves: Dict[Tuple[Any, Any], Set[Any]] = {}
        for q, a, r in edges:
            moves.setdefault((q, a), set()).add(r)
        return build_nfa(states, machine.alphabet, moves, initial, finals)
    labels = {(q, r): a for q, a, r in edges}
    return build_gnfa(states, machine.alphabet, labels, initial, next(iter(machine.finals)))


def render_dot(source: str, fmt: str) -> bytes:
    """Render DOT source with the Graphviz executable. Complexity: delegated to Graphviz."""
    import shutil
    import subprocess

    executable = shutil.which('dot')
    if executable is None:
        raise RuntimeError('Graphviz executable "dot" not found in PATH')
    result = subprocess.run(
        [executable, '-T' + fmt],
        input=source.encode('utf-8'),
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode('utf-8', 'replace'))
    return result.stdout
