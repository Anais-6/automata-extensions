from typing import Any, Dict, Iterable, List, Tuple

from .regex import EMPTY, Regex, concat, star, union


def arden(a: Regex, b: Regex) -> Regex:
    """Least solution of X = aX | b, namely a*b."""
    return concat(star(a), b).simplify()


class EquationSystem:
    """Linear system X_i = ⊕_j C[i][j] X_j ⊕ K[i] over regular expressions.

    The system is solved by Gaussian elimination with Arden's lemma.
    """

    def __init__(
        self,
        variables: Iterable[Any],
        coefficients: Dict[Tuple[Any, Any], Regex],
        constants: Dict[Any, Regex],
    ) -> None:
        self.variables = tuple(variables)
        self.coefficients = dict(coefficients)
        self.constants = dict(constants)

    def solve(self) -> Dict[Any, Regex]:
        """Least solution of the system. Complexity: O(n^3) operations on expressions."""
        names = list(self.variables)
        n = len(names)
        coeff = [
            [self.coefficients.get((names[i], names[j]), EMPTY) for j in range(n)]
            for i in range(n)
        ]
        const = [self.constants.get(name, EMPTY) for name in names]
        for i in range(n):
            if coeff[i][i] != EMPTY:
                loop = star(coeff[i][i])
                for j in range(n):
                    if j != i:
                        coeff[i][j] = concat(loop, coeff[i][j])
                const[i] = concat(loop, const[i])
                coeff[i][i] = EMPTY
            for k in range(i + 1, n):
                c = coeff[k][i]
                if c == EMPTY:
                    continue
                coeff[k][i] = EMPTY
                for j in range(n):
                    coeff[k][j] = union(coeff[k][j], concat(c, coeff[i][j]))
                const[k] = union(const[k], concat(c, const[i]))
        solution: List[Regex] = [EMPTY] * n
        for i in reversed(range(n)):
            expr = const[i]
            for j in range(i + 1, n):
                expr = union(expr, concat(coeff[i][j], solution[j]))
            solution[i] = expr.simplify()
        return dict(zip(names, solution))
