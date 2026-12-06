from ..._core import Machine, fresh_state, ordered, state_name


class GrammaireMixin:
    """Conversion of finite automata into regular grammars."""

    __slots__ = ()

    def to_right_grammar(self):
        """Right-linear grammar: one variable per state, q -> a r for each transition.

        Complexity: O(|Q| + |E|)
        """
        from ...grammar import RegularGrammar

        machine = Machine(self.remove_epsilon())
        names = {q: state_name(q) for q in machine.states}
        productions = {(names[q], (a, names[r])) for q, a, r in machine.edges}
        productions |= {(names[q], ()) for q in machine.finals}
        return RegularGrammar(
            set(names.values()), machine.alphabet, productions, names[machine.initial]
        )

    def to_left_grammar(self):
        """Left-linear grammar: r -> q a for each transition q -a-> r.

        Complexity: O(|Q| + |E|)
        """
        from ...grammar import RegularGrammar

        machine = Machine(self.remove_epsilon())
        names = {q: state_name(q) for q in machine.states}
        start = fresh_state(set(names.values()), 'S')
        productions = {(names[r], (names[q], a)) for q, a, r in machine.edges}
        productions.add((names[machine.initial], ()))
        productions |= {(start, (names[f],)) for f in ordered(machine.finals)}
        return RegularGrammar(
            set(names.values()) | {start}, machine.alphabet, productions, start
        )

    def to_grammar(self):
        """Alias of to_right_grammar.

        Complexity: O(|Q| + |E|)
        """
        return self.to_right_grammar()
