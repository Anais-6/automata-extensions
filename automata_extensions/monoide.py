"""Monoïde de transition et monoïde syntaxique (n°62).

Chaque mot u induit sur les états d'un DFA complet la transformation
``q -> q·u`` (état atteint depuis q en lisant u). Ces transformations,
munies de la composition (uv = « u puis v »), forment le *monoïde de
transition* ; deux mots ont la même image exactement quand aucun état ne
les sépare. Pour le DFA minimal d'un langage L, c'est le *monoïde
syntaxique* de L : u ≡ v si et seulement si, pour tous mots x et y,
xuy ∈ L ⇔ xvy ∈ L.

Chaque élément est désigné par son plus petit mot (plus court d'abord,
puis ordre alphabétique) ; le mot vide désigne l'élément neutre.

Référence : J.-É. Pin, *Mathematical Foundations of Automata Theory*,
chapitre IV ; Hopcroft, Motwani et Ullman.
"""

from collections import deque
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, Iterable, Mapping, Optional, Tuple

State = Any
Transformation = Tuple[int, ...]


@dataclass(frozen=True)
class TransitionMonoid:
    """Monoïde des transformations induites par les mots sur un DFA.

    Attributes
    ----------
    states : états du DFA complet, dans l'ordre des indices.
    alphabet : lettres, triées.
    moves : transformation de chaque lettre (indices d'états).
    representatives : plus petit mot de chaque élément, du plus court au
        plus long ; le premier est le mot vide (élément neutre).
    transformations : transformation de chaque représentant.
    initial : indice de l'état initial.
    finals : indices des états finals.
    """

    states: Tuple[State, ...]
    alphabet: Tuple[str, ...]
    moves: Tuple[Transformation, ...]
    representatives: Tuple[str, ...]
    transformations: Tuple[Transformation, ...]
    initial: int
    finals: FrozenSet[int]

    @classmethod
    def of(cls, automaton: Any) -> "TransitionMonoid":
        """Construire le monoïde de transition d'un automate.

        Un DFA partiel est complété par un puits (voir ``complete``) ;
        un NFA ou un GNFA est d'abord déterminisé. Tous les états du DFA
        comptent, accessibles ou non.

        Parameters
        ----------
        automaton : DFA, NFA ou GNFA étendu.

        Returns
        -------
        TransitionMonoid
            Éléments découverts en largeur : chaque élément reçoit son
            plus petit mot.

        Complexity
        ----------
        O(m · |Σ| · |Q|) pour un monoïde de m éléments.

        References
        ----------
        J.-É. Pin, Mathematical Foundations of Automata Theory, ch. IV.
        """
        machine = (
            automaton.complete()
            if _is_dfa(automaton)
            else automaton.determinize()
        )
        states = tuple(sorted(machine.states, key=repr))
        index = {q: i for i, q in enumerate(states)}
        alphabet = tuple(sorted(machine.input_symbols))
        moves = tuple(
            tuple(index[machine.transitions[q][a]] for q in states)
            for a in alphabet
        )
        identity = tuple(range(len(states)))
        words: Dict[Transformation, str] = {identity: ""}
        queue = deque([identity])
        while queue:
            current = queue.popleft()
            for letter, move in zip(alphabet, moves):
                image = tuple(move[i] for i in current)
                if image not in words:
                    words[image] = words[current] + letter
                    queue.append(image)
        return cls(
            states=states,
            alphabet=alphabet,
            moves=moves,
            representatives=tuple(words.values()),
            transformations=tuple(words),
            initial=index[machine.initial_state],
            finals=frozenset(index[q] for q in machine.final_states),
        )

    # -- accès -----------------------------------------------------------

    def __len__(self) -> int:
        return len(self.representatives)

    def __iter__(self):
        return iter(self.representatives)

    def __contains__(self, representative: object) -> bool:
        return representative in self.representatives

    @property
    def identity(self) -> str:
        """Représentant de l'élément neutre (le mot vide).

        Returns
        -------
        str
        """
        return self.representatives[0]

    def _lookup(self) -> Dict[Transformation, str]:
        return dict(zip(self.transformations, self.representatives))

    def _image(self, word: Iterable[str]) -> Transformation:
        position = {a: k for k, a in enumerate(self.alphabet)}
        current = tuple(range(len(self.states)))
        for letter in word:
            if letter not in position:
                raise ValueError(f"Symbole hors de l'alphabet : {letter!r}")
            move = self.moves[position[letter]]
            current = tuple(move[i] for i in current)
        return current

    def transformation(self, word: Iterable[str]) -> Tuple[State, ...]:
        """Transformation induite par un mot : l'état atteint depuis chaque
        état de ``states`` en lisant le mot.

        Returns
        -------
        tuple
            Images des états, dans l'ordre de ``states``.

        Raises
        ------
        ValueError
            Si le mot contient un symbole hors de l'alphabet.

        Complexity
        ----------
        O(|word| · |Q|).
        """
        return tuple(self.states[i] for i in self._image(word))

    def element(self, word: Iterable[str]) -> str:
        """Élément du monoïde (son représentant) auquel appartient un mot.

        Returns
        -------
        str
            Plus petit mot qui induit la même transformation.

        Raises
        ------
        ValueError
            Si le mot contient un symbole hors de l'alphabet.

        Complexity
        ----------
        O(|word| · |Q| + m).
        """
        return self._lookup()[self._image(word)]

    def multiply(self, u: Iterable[str], v: Iterable[str]) -> str:
        """Produit de deux éléments : composition « u puis v ».

        Les arguments sont des mots (en particulier des représentants) ;
        le produit est calculé sur les transformations, sans lire uv.

        Returns
        -------
        str
            Représentant de la classe de uv.

        Raises
        ------
        ValueError
            Symbole hors de l'alphabet.

        Complexity
        ----------
        O(|Q| + m).
        """
        first, second = self._image(u), self._image(v)
        return self._lookup()[tuple(second[i] for i in first)]

    def cayley_table(self) -> Mapping[Tuple[str, str], str]:
        """Table de multiplication (de Cayley) du monoïde.

        Returns
        -------
        Mapping
            ``{(u, v): uv}`` pour tous les représentants u et v (lecture
            seule).

        Complexity
        ----------
        O(m² · |Q|).
        """
        lookup = self._lookup()
        return MappingProxyType(
            {
                (u, v): lookup[tuple(g[i] for i in f)]
                for u, f in zip(self.representatives, self.transformations)
                for v, g in zip(self.representatives, self.transformations)
            }
        )

    # -- propriétés algébriques -----------------------------------------

    def idempotents(self) -> FrozenSet[str]:
        """Éléments e tels que ee = e.

        Returns
        -------
        frozenset of str

        Complexity
        ----------
        O(m · |Q|).
        """
        table = self.cayley_table()
        return frozenset(e for e in self.representatives if table[(e, e)] == e)

    def zero(self) -> Optional[str]:
        """Élément absorbant z (zx = xz = z pour tout x), s'il existe.

        Returns
        -------
        str or None

        Complexity
        ----------
        O(m²).
        """
        table = self.cayley_table()
        for z in self.representatives:
            if all(table[(z, x)] == z == table[(x, z)]
                   for x in self.representatives):
                return z
        return None

    def is_commutative(self) -> bool:
        """Dire si xy = yx pour tous les éléments.

        Returns
        -------
        bool

        Complexity
        ----------
        O(m²).
        """
        table = self.cayley_table()
        return all(
            table[(x, y)] == table[(y, x)]
            for x in self.representatives for y in self.representatives
        )

    def is_group(self) -> bool:
        """Dire si tout élément est inversible (le monoïde est un groupe).

        Returns
        -------
        bool

        Complexity
        ----------
        O(m²).
        """
        table = self.cayley_table()
        one = self.identity
        return all(
            any(table[(x, y)] == one == table[(y, x)]
                for y in self.representatives)
            for x in self.representatives
        )

    def is_aperiodic(self) -> bool:
        """Dire si le monoïde est apériodique : xⁿ = xⁿ⁺¹ pour un n.

        Pour un monoïde syntaxique, c'est équivalent à ce que le langage
        soit sans étoile (théorème de Schützenberger).

        Returns
        -------
        bool

        Complexity
        ----------
        O(m² ).

        References
        ----------
        M.-P. Schützenberger, On finite monoids having only trivial
        subgroups, 1965.
        """
        table = self.cayley_table()
        for x in self.representatives:
            seen, power = [], x
            while power not in seen:
                seen.append(power)
                power = table[(power, x)]
            # la suite des puissances est ultimement périodique de période
            # len(seen) - seen.index(power)
            if len(seen) - seen.index(power) != 1:
                return False
        return True

    # -- lien avec le langage -------------------------------------------

    def accepting(self) -> FrozenSet[str]:
        """Éléments dont l'image envoie l'état initial sur un état final.

        Returns
        -------
        frozenset of str
            Un mot appartient au langage exactement quand son élément est
            dans cet ensemble.

        Complexity
        ----------
        O(m).
        """
        return frozenset(
            rep
            for rep, image in zip(self.representatives, self.transformations)
            if image[self.initial] in self.finals
        )

    def recognizes(self, word: Iterable[str]) -> bool:
        """Dire si le mot appartient au langage : element(word) ∈ accepting.

        Returns
        -------
        bool

        Raises
        ------
        ValueError
            Symbole hors de l'alphabet.

        Complexity
        ----------
        O(|word| · |Q| + m).
        """
        return self._image(word)[self.initial] in self.finals


@dataclass(frozen=True)
class SyntacticMonoid(TransitionMonoid):
    """Monoïde syntaxique : monoïde de transition du DFA minimal."""

    @classmethod
    def of(cls, automaton: Any) -> "SyntacticMonoid":
        """Construire le monoïde syntaxique du langage d'un automate.

        Le langage est d'abord minimisé (voir ``minimize``), donc deux
        automates équivalents donnent exactement le même monoïde.

        Parameters
        ----------
        automaton : DFA, NFA ou GNFA étendu.

        Returns
        -------
        SyntacticMonoid

        Complexity
        ----------
        Celle de la minimisation, puis O(m · |Σ| · n) pour n classes de
        Nerode et m éléments.

        References
        ----------
        J.-É. Pin, Mathematical Foundations of Automata Theory, ch. IV.
        """
        base = TransitionMonoid.of(automaton.minimize())
        return cls(**{
            name: getattr(base, name)
            for name in base.__dataclass_fields__
        })

    def syntactic_class(self, word: Iterable[str]) -> str:
        """Classe syntaxique d'un mot : le plus petit mot équivalent.

        u ≡ v quand xuy ∈ L ⇔ xvy ∈ L pour tous mots x et y.

        Returns
        -------
        str

        Raises
        ------
        ValueError
            Symbole hors de l'alphabet.

        Complexity
        ----------
        O(|word| · |Q| + m).
        """
        return self.element(word)


def _is_dfa(automaton: Any) -> bool:
    from automata.fa.dfa import DFA

    return isinstance(automaton, DFA)


__all__ = ["SyntacticMonoid", "TransitionMonoid"]
