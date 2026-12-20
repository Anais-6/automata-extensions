"""Grammaires, grammaires régulières et arbres de dérivation (n°55, n°56).

Une grammaire est un quadruplet immuable (V, T, P, S). Les productions
sont des couples ``(variable, membre droit)`` où le membre droit est un
tuple de symboles ; le tuple vide représente ε.

- ``ContextFreeGrammar`` : analyse d'un mot (arbre de dérivation),
  dérivations gauche et droite, variables annulables, rendement minimal.
- ``RegularGrammar`` : grammaire linéaire à droite ou à gauche,
  convertible en automate (n°55) ; la conversion inverse est dans
  ``fa.mixins.grammaire``.

Référence : Hopcroft, Motwani et Ullman, *Introduction to Automata
Theory, Languages, and Computation*, chapitres 4 à 6.
"""

from dataclasses import dataclass
from typing import (
    Dict,
    FrozenSet,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

Symbol = str
Rhs = Tuple[Symbol, ...]
Production = Tuple[Symbol, Rhs]

EPSILON = "ε"


# ----------------------------------------------------------------------
# Arbres de dérivation (n°56)
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Leaf:
    """Feuille : un terminal, ou ``ε`` pour une production vide."""

    symbol: Symbol


@dataclass(frozen=True)
class Node:
    """Nœud interne : une variable et les enfants de sa production."""

    symbol: Symbol
    children: Tuple[Union["Node", Leaf], ...]


Tree = Union[Node, Leaf]


@dataclass(frozen=True)
class ParseTree:
    """Arbre de dérivation d'un mot dans une grammaire (n°56)."""

    root: Node

    def word(self) -> str:
        """Mot dérivé : les feuilles de gauche à droite, sans ``ε``.

        Returns
        -------
        str

        Complexity
        ----------
        O(n) pour n nœuds.
        """
        return "".join(
            leaf.symbol for leaf in _leaves(self.root)
            if leaf.symbol != EPSILON
        )

    def depth(self) -> int:
        """Hauteur de l'arbre, en nombre d'arêtes (0 pour une feuille).

        Returns
        -------
        int

        Complexity
        ----------
        O(n).
        """
        return _height(self.root)

    def size(self) -> int:
        """Nombre de nœuds (feuilles comprises).

        Returns
        -------
        int

        Complexity
        ----------
        O(n).
        """
        return _count(self.root)

    def productions(self) -> List[Production]:
        """Productions utilisées, dans l'ordre du parcours préfixe.

        Ce parcours est exactement la suite des productions d'une
        dérivation gauche : ``tree_from_productions`` reconstruit
        l'arbre à partir d'elle.

        Returns
        -------
        list of (str, tuple of str)

        Complexity
        ----------
        O(n).
        """
        found: List[Production] = []

        def visit(node: Tree) -> None:
            if isinstance(node, Leaf):
                return
            kids = node.children
            if len(kids) == 1 and kids[0] == Leaf(EPSILON):
                found.append((node.symbol, ()))
            else:
                found.append((node.symbol, tuple(k.symbol for k in kids)))
            for kid in kids:
                visit(kid)

        visit(self.root)
        return found

    def to_dot(self) -> str:
        """Écrire l'arbre au format DOT de Graphviz.

        Returns
        -------
        str
            Un ``digraph`` ; les variables sont des ellipses, les
            feuilles des rectangles, les enfants gardent leur ordre.

        Complexity
        ----------
        O(n).
        """
        lines = ["digraph tree {", "  ordering=out;"]
        counter = [0]

        def visit(node: Tree) -> str:
            name = f"n{counter[0]}"
            counter[0] += 1
            label = node.symbol.replace("\\", "\\\\").replace('"', '\\"')
            shape = "box" if isinstance(node, Leaf) else "ellipse"
            lines.append(f'  {name} [label="{label}", shape={shape}];')
            if isinstance(node, Node):
                for kid in node.children:
                    lines.append(f"  {name} -> {visit(kid)};")
            return name

        visit(self.root)
        lines.append("}")
        return "\n".join(lines)

    def svg(self, path: Optional[str] = None) -> str:
        """Dessiner l'arbre en SVG avec Graphviz (commande ``dot``).

        Parameters
        ----------
        path : fichier de sortie (optionnel).

        Returns
        -------
        str
            Texte SVG de l'arbre.

        Raises
        ------
        GraphvizNotFoundError
            Si ``dot`` est introuvable (installer Graphviz).
        RuntimeError
            Si Graphviz échoue.

        Complexity
        ----------
        O(n) pour écrire le DOT, puis délégué à Graphviz.
        """
        import subprocess

        from .fa.mixins.visualisation import GraphvizNotFoundError, _find_dot

        executable = _find_dot()
        if executable is None:
            raise GraphvizNotFoundError(
                "Graphviz est introuvable : installez-le "
                "(winget install Graphviz.Graphviz)."
            )
        result = subprocess.run(
            [executable, "-Tsvg"],
            input=self.to_dot().encode("utf-8"),
            capture_output=True,
            timeout=60,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "Graphviz a échoué : "
                + result.stderr.decode("utf-8", "replace")
            )
        text = result.stdout.decode("utf-8").replace("\r\n", "\n")
        if path is not None:
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
        return text

    def __str__(self) -> str:
        return _show(self.root)


def _leaves(node: Tree) -> List[Leaf]:
    if isinstance(node, Leaf):
        return [node]
    return [leaf for kid in node.children for leaf in _leaves(kid)]


def _height(node: Tree) -> int:
    if isinstance(node, Leaf):
        return 0
    return 1 + max(_height(kid) for kid in node.children)


def _count(node: Tree) -> int:
    if isinstance(node, Leaf):
        return 1
    return 1 + sum(_count(kid) for kid in node.children)


def _show(node: Tree) -> str:
    if isinstance(node, Leaf):
        return node.symbol
    return node.symbol + "(" + " ".join(_show(k) for k in node.children) + ")"


# ----------------------------------------------------------------------
# Grammaires
# ----------------------------------------------------------------------


class Grammar:
    """Grammaire immuable (V, T, P, S)."""

    __slots__ = ("variables", "terminals", "productions", "start")

    def __init__(
        self,
        variables: Iterable[Symbol],
        terminals: Iterable[Symbol],
        productions: Iterable[Tuple[Symbol, Iterable[Symbol]]],
        start: Symbol,
    ) -> None:
        """Construire et valider une grammaire.

        Raises
        ------
        ValueError
            Variables et terminaux non disjoints, symbole de production
            inconnu, ``ε`` utilisé comme symbole, ou axiome inconnu.
        """
        variables = frozenset(variables)
        terminals = frozenset(terminals)
        if variables & terminals:
            raise ValueError("Variables et terminaux doivent être disjoints.")
        if EPSILON in variables | terminals:
            raise ValueError("« ε » est réservé au mot vide.")
        rules: List[Production] = []
        for lhs, rhs in productions:
            rhs = tuple(rhs)
            if lhs not in variables:
                raise ValueError(f"Partie gauche inconnue : {lhs!r}")
            unknown = [s for s in rhs if s not in variables | terminals]
            if unknown:
                raise ValueError(f"Symboles inconnus : {unknown}")
            if (lhs, rhs) not in rules:
                rules.append((lhs, rhs))
        if start not in variables:
            raise ValueError(f"Axiome inconnu : {start!r}")
        object.__setattr__(self, "variables", variables)
        object.__setattr__(self, "terminals", terminals)
        object.__setattr__(self, "productions", tuple(rules))
        object.__setattr__(self, "start", start)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Les grammaires sont immuables.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("Les grammaires sont immuables.")

    def _key(self) -> Tuple:
        return (
            self.variables,
            self.terminals,
            frozenset(self.productions),
            self.start,
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Grammar) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    @classmethod
    def from_text(cls, text: str, start: Optional[str] = None) -> "Grammar":
        """Lire une grammaire écrite ligne à ligne, ``S -> aSb | ε``.

        Chaque symbole est un caractère. Les parties gauches sont les
        variables, tous les autres symboles sont des terminaux ; les
        espaces sont ignorés et ``ε`` (ou une alternative vide) désigne
        le mot vide.

        Parameters
        ----------
        text : une règle par ligne (alternatives séparées par ``|``).
        start : axiome ; par défaut, la partie gauche de la 1re ligne.

        Returns
        -------
        Grammar
            Instance de la classe appelante.

        Raises
        ------
        ValueError
            Ligne sans ``->``, partie gauche qui n'est pas un caractère,
            texte vide.

        Complexity
        ----------
        O(n) pour un texte de n caractères.
        """
        rules: List[Production] = []
        for line in text.splitlines():
            if not line.strip():
                continue
            if "->" not in line:
                raise ValueError(f"Règle sans « -> » : {line!r}")
            left, right = line.split("->", 1)
            left = left.strip()
            if len(left) != 1:
                raise ValueError(f"Partie gauche invalide : {left!r}")
            for alternative in right.split("|"):
                symbols = alternative.replace(" ", "").replace(EPSILON, "")
                rules.append((left, tuple(symbols)))
        if not rules:
            raise ValueError("Grammaire vide.")
        variables = {lhs for lhs, _ in rules}
        terminals = {s for _, rhs in rules for s in rhs} - variables
        return cls(variables, terminals, rules, start or rules[0][0])

    def to_text(self) -> str:
        """Écrire la grammaire, une ligne par variable.

        Returns
        -------
        str
            Symboles séparés par des espaces, ``ε`` pour le mot vide ;
            les variables sont dans l'ordre de leur première production.

        Complexity
        ----------
        O(|P|).
        """
        order: List[Symbol] = []
        for lhs, _ in self.productions:
            if lhs not in order:
                order.append(lhs)
        lines = []
        for variable in order:
            alternatives = [
                " ".join(rhs) if rhs else EPSILON
                for lhs, rhs in self.productions
                if lhs == variable
            ]
            lines.append(f"{variable} -> " + " | ".join(alternatives))
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_text()

    def is_right_linear(self) -> bool:
        """Toutes les productions sont de la forme A → w ou A → w B.

        Returns
        -------
        bool
            ``w`` est un mot de terminaux (éventuellement vide), ``B``
            une variable.

        Complexity
        ----------
        O(|P|).
        """
        return all(
            all(s in self.terminals for s in rhs[:-1])
            for _, rhs in self.productions
        )

    def is_left_linear(self) -> bool:
        """Toutes les productions sont de la forme A → w ou A → B w.

        Returns
        -------
        bool

        Complexity
        ----------
        O(|P|).
        """
        return all(
            all(s in self.terminals for s in rhs[1:])
            for _, rhs in self.productions
        )


class ContextFreeGrammar(Grammar):
    """Grammaire hors-contexte : analyse, dérivations, arbres (n°56)."""

    __slots__ = ()

    def _chart(self, word: Sequence[Symbol]) -> Dict[Tuple, Tuple]:
        """Tableau d'analyse : pour chaque (variable, i, j) dérivant
        ``word[i:j]``, la production choisie et les bornes de ses
        symboles. Un témoin n'est ajouté que si ses enfants le sont déjà,
        donc les arbres sont finis même avec des cycles A ⇒ A."""
        chart: Dict[Tuple, Tuple] = {}
        size = len(word)
        for length in range(size + 1):
            for i in range(size - length + 1):
                j = i + length
                changed = True
                while changed:
                    changed = False
                    for index, (lhs, rhs) in enumerate(self.productions):
                        if (lhs, i, j) in chart:
                            continue
                        cuts = self._cuts(rhs, word, i, j, chart)
                        if cuts is not None:
                            chart[(lhs, i, j)] = (index, cuts)
                            changed = True
        return chart

    def _cuts(
        self, rhs: Rhs, word: Sequence[Symbol], i: int, j: int, chart: Dict
    ) -> Optional[Tuple[int, ...]]:
        """Bornes (i = b0 ≤ … ≤ bk = j) découpant ``word[i:j]`` selon
        ``rhs``, ou ``None``."""

        def search(position: int, at: int) -> Optional[Tuple[int, ...]]:
            if position == len(rhs):
                return (at,) if at == j else None
            symbol = rhs[position]
            if symbol in self.terminals:
                if at < j and word[at] == symbol:
                    rest = search(position + 1, at + 1)
                    return None if rest is None else (at,) + rest
                return None
            for end in range(at, j + 1):
                if (symbol, at, end) in chart:
                    rest = search(position + 1, end)
                    if rest is not None:
                        return (at,) + rest
            return None

        return search(0, i)

    def parse(self, word: Iterable[Symbol]) -> Optional[ParseTree]:
        """Construire un arbre de dérivation du mot (n°56).

        Analyse par programmation dynamique sur tous les facteurs du mot,
        valable pour toute grammaire hors-contexte (productions ε,
        règles unité, récursivité gauche, cycles). Parmi plusieurs arbres
        possibles, on prend le premier dans l'ordre des productions.

        Parameters
        ----------
        word : suite de terminaux (une chaîne ou un itérable de symboles).

        Returns
        -------
        ParseTree or None
            ``None`` si la grammaire ne génère pas le mot.

        Complexity
        ----------
        O(n³ · |P| · n^(k-1)) pour un mot de longueur n et des membres
        droits de longueur au plus k.

        References
        ----------
        Cocke–Younger–Kasami ; Hopcroft, Motwani & Ullman, chapitre 7.
        """
        symbols = tuple(word)
        chart = self._chart(symbols)
        if (self.start, 0, len(symbols)) not in chart:
            return None

        def build(variable: Symbol, i: int, j: int) -> Node:
            index, cuts = chart[(variable, i, j)]
            rhs = self.productions[index][1]
            if not rhs:
                return Node(variable, (Leaf(EPSILON),))
            kids: List[Tree] = []
            for position, symbol in enumerate(rhs):
                if symbol in self.terminals:
                    kids.append(Leaf(symbol))
                else:
                    kids.append(
                        build(symbol, cuts[position], cuts[position + 1])
                    )
            return Node(variable, tuple(kids))

        return ParseTree(build(self.start, 0, len(symbols)))

    def generates(self, word: Iterable[Symbol]) -> bool:
        """Dire si la grammaire génère le mot.

        Returns
        -------
        bool

        Complexity
        ----------
        Celle de ``parse``.
        """
        return self.parse(word) is not None

    def tree_from_productions(
        self, rules: Iterable[Tuple[Symbol, Iterable[Symbol]]]
    ) -> ParseTree:
        """Reconstruire l'arbre d'une dérivation gauche (n°56).

        Parameters
        ----------
        rules : productions appliquées, dans l'ordre d'une dérivation
            gauche à partir de l'axiome (c'est l'ordre de
            ``ParseTree.productions``).

        Returns
        -------
        ParseTree

        Raises
        ------
        ValueError
            Production absente de la grammaire ou qui ne s'applique pas à
            la variable la plus à gauche, suite trop courte ou trop
            longue.

        Complexity
        ----------
        O(n) pour n productions.
        """
        sequence = [(lhs, tuple(rhs)) for lhs, rhs in rules]
        position = [0]

        def build(symbol: Symbol) -> Tree:
            if symbol in self.terminals:
                return Leaf(symbol)
            if position[0] >= len(sequence):
                raise ValueError("Dérivation trop courte.")
            rule = sequence[position[0]]
            position[0] += 1
            if rule not in self.productions:
                raise ValueError(f"Production inconnue : {rule!r}")
            if rule[0] != symbol:
                raise ValueError(
                    f"{rule!r} ne s'applique pas à la variable {symbol!r}."
                )
            kids = tuple(build(s) for s in rule[1]) or (Leaf(EPSILON),)
            return Node(symbol, kids)

        root = build(self.start)
        if position[0] != len(sequence):
            raise ValueError("Dérivation trop longue.")
        return ParseTree(root)  # type: ignore[arg-type]

    def _derivation(
        self, word: Iterable[Symbol], rightmost: bool
    ) -> Optional[List[Rhs]]:
        tree = self.parse(word)
        if tree is None:
            return None
        form: List[Tree] = [tree.root]
        steps: List[Rhs] = [(tree.root.symbol,)]
        while any(isinstance(x, Node) for x in form):
            places = [k for k, x in enumerate(form) if isinstance(x, Node)]
            k = places[-1] if rightmost else places[0]
            node = form[k]
            assert isinstance(node, Node)
            form[k:k + 1] = [
                kid for kid in node.children if kid != Leaf(EPSILON)
            ]
            steps.append(tuple(x.symbol for x in form))
        return steps

    def leftmost_derivation(self, word: Iterable[Symbol]) -> Optional[List[Rhs]]:
        """Dérivation gauche du mot : formes sentencielles successives.

        À chaque pas, la variable la plus à gauche est remplacée par le
        membre droit d'une de ses productions.

        Returns
        -------
        list of tuple, or None
            De ``(axiome,)`` jusqu'au mot ; ``None`` s'il n'est pas
            généré.

        Complexity
        ----------
        Celle de ``parse``.
        """
        return self._derivation(word, False)

    def rightmost_derivation(
        self, word: Iterable[Symbol]
    ) -> Optional[List[Rhs]]:
        """Dérivation droite du mot (variable la plus à droite d'abord).

        Returns
        -------
        list of tuple, or None

        Complexity
        ----------
        Celle de ``parse``.
        """
        return self._derivation(word, True)

    def derive(self, word: Iterable[Symbol]) -> Optional[List[Rhs]]:
        """Synonyme de ``leftmost_derivation``."""
        return self.leftmost_derivation(word)

    def nullable_variables(self) -> FrozenSet[Symbol]:
        """Variables qui dérivent le mot vide.

        Returns
        -------
        frozenset of str

        Complexity
        ----------
        O(|V| · |P|).
        """
        found: set = set()
        changed = True
        while changed:
            changed = False
            for lhs, rhs in self.productions:
                if lhs not in found and all(s in found for s in rhs):
                    found.add(lhs)
                    changed = True
        return frozenset(found)

    def min_yield(self) -> Dict[Symbol, float]:
        """Longueur du plus court mot dérivé de chaque variable.

        Returns
        -------
        dict
            ``float('inf')`` pour une variable improductive.

        Complexity
        ----------
        O(|V| · |P| · k) pour des membres droits de longueur au plus k.
        """
        best = {v: float("inf") for v in self.variables}
        changed = True
        while changed:
            changed = False
            for lhs, rhs in self.productions:
                cost = sum(1 if s in self.terminals else best[s] for s in rhs)
                if cost < best[lhs]:
                    best[lhs] = cost
                    changed = True
        return best


class RegularGrammar(ContextFreeGrammar):
    """Grammaire linéaire à droite ou à gauche (n°55)."""

    __slots__ = ()

    def __init__(
        self,
        variables: Iterable[Symbol],
        terminals: Iterable[Symbol],
        productions: Iterable[Tuple[Symbol, Iterable[Symbol]]],
        start: Symbol,
    ) -> None:
        """Construire la grammaire ; elle doit être linéaire d'un côté.

        Raises
        ------
        ValueError
            Si elle n'est ni linéaire à droite ni linéaire à gauche, ou
            en cas d'erreur de validation de ``Grammar``.
        """
        super().__init__(variables, terminals, productions, start)
        if not (self.is_right_linear() or self.is_left_linear()):
            raise ValueError(
                "La grammaire n'est ni linéaire à droite ni à gauche."
            )

    def _mirror(self) -> "RegularGrammar":
        """Grammaire du langage miroir (membres droits retournés)."""
        return RegularGrammar(
            self.variables,
            self.terminals,
            [(lhs, rhs[::-1]) for lhs, rhs in self.productions],
            self.start,
        )

    def _right_linear_nfa(self):
        """NFA d'une grammaire linéaire à droite : un état par variable,
        un état final, des états intermédiaires pour les mots."""
        from .fa import ExtendedNFA

        used = set(self.variables)

        def fresh(base: str) -> str:
            name, number = base, 0
            while name in used:
                number += 1
                name = f"{base}.{number}"
            used.add(name)
            return name

        final = fresh("$")
        table: Dict[str, Dict[str, set]] = {v: {} for v in self.variables}
        table[final] = {}

        def link(source: str, label: str, target: str) -> None:
            table.setdefault(source, {}).setdefault(label, set()).add(target)

        for lhs, rhs in self.productions:
            if rhs and rhs[-1] in self.variables:
                letters, target = rhs[:-1], rhs[-1]
            else:
                letters, target = rhs, final
            current = lhs
            for letter in letters[:-1]:
                middle = fresh(lhs)
                table[middle] = {}
                link(current, letter, middle)
                current = middle
            link(current, letters[-1] if letters else "", target)
        return ExtendedNFA(
            states=set(table),
            input_symbols=set(self.terminals),
            transitions=table,
            initial_state=self.start,
            final_states={final},
        )

    def to_nfa(self):
        """Construire un NFA reconnaissant le langage de la grammaire (n°55).

        Grammaire linéaire à droite : un état par variable plus un état
        final ; A → w B devient un chemin de A à B qui lit w (ε si w est
        vide), A → w un chemin de A à l'état final. Grammaire linéaire à
        gauche : on construit l'automate de la grammaire miroir (membres
        droits retournés), puis on le retourne.

        Returns
        -------
        ExtendedNFA
            ε-NFA de même langage.

        Complexity
        ----------
        O(|P| + |V| + somme des longueurs des membres droits).

        References
        ----------
        Hopcroft, Motwani & Ullman, section 3.3.
        """
        if self.is_right_linear():
            return self._right_linear_nfa()
        return self._mirror()._right_linear_nfa().reverse()

    def to_dfa(self):
        """Construire le DFA minimal complet du langage (n°55).

        Returns
        -------
        ExtendedDFA

        Complexity
        ----------
        O(2^n) au pire pour n états du NFA (déterminisation).
        """
        return self.to_nfa().minimize()


__all__ = [
    "ContextFreeGrammar",
    "Grammar",
    "Leaf",
    "Node",
    "ParseTree",
    "RegularGrammar",
]
