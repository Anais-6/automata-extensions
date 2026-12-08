"""Élimination d'états d'un ε-AFEND normalisé (n°39).

Un ε-AFEND *normalisé* est un GNFA : un état initial sans transition
entrante, un unique état final sans transition sortante, et des
transitions étiquetées par des expressions régulières. L'élimination d'un
état intermédiaire s remplace tout chemin p -> s -> q par une arête
p -> q d'étiquette R(p,s) R(s,s)* R(s,q).

Les expressions sont manipulées sous forme d'arbres puis écrites avec la
syntaxe de ``NFA.from_regex`` de la bibliothèque : union ``|``, étoile
``*``, option ``?`` et concaténation par juxtaposition.

Référence : Hopcroft, Motwani et Ullman, *Introduction to Automata
Theory, Languages, and Computation*, section sur les expressions
régulières (conversion automate -> expression).
"""

from typing import Any, Dict, Iterable, List, Optional, Tuple

from automata.fa.gnfa import GNFA

from .vers_regex import VersRegexMixin

State = Any
Labels = Dict[Tuple[State, State], Any]

EPSILON = ""
SPECIAL = frozenset("()*+?|&.^~{}[]\\")

# Arbres d'expressions : tuples hachables.
EMPTY = ("empty",)
EPS = ("eps",)


def _sym(text: str) -> Tuple:
    """Étiquette brute : un symbole ou une expression déjà écrite."""
    return ("raw", text)


def _union(*parts: Tuple) -> Tuple:
    members: List[Tuple] = []
    for part in parts:
        for item in part[1] if part[0] == "union" else (part,):
            if item != EMPTY and item not in members:
                members.append(item)
    if not members:
        return EMPTY
    if len(members) == 1:
        return members[0]
    return ("union", tuple(members))


def _cat(*parts: Tuple) -> Tuple:
    members: List[Tuple] = []
    for part in parts:
        if part == EMPTY:
            return EMPTY
        for item in part[1] if part[0] == "cat" else (part,):
            if item != EPS:
                members.append(item)
    if not members:
        return EPS
    if len(members) == 1:
        return members[0]
    return ("cat", tuple(members))


def _star(part: Tuple) -> Tuple:
    if part in (EMPTY, EPS):
        return EPS
    if part[0] == "star":
        return part
    if part[0] == "union":
        rest = [m for m in part[1] if m != EPS]
        part = _union(*rest)
    return ("star", part)


def _simple(text: str) -> bool:
    return bool(text) and all(c not in SPECIAL for c in text)


def _write(expr: Tuple, level: int = 0) -> str:
    """Écrire une expression.

    Niveau 0 : union, 1 : concaténation, 2 : opérande d'une étoile.
    """
    kind = expr[0]
    if kind == "empty":
        raise ValueError("L'expression vide n'a pas d'écriture.")
    if kind == "eps":
        return ""
    if kind == "raw":
        text = expr[1]
        if level == 0 or (level == 1 and _simple(text)):
            return text
        if level == 2 and len(text) == 1 and _simple(text):
            return text
        return "(" + text + ")"
    if kind == "star":
        return _write(expr[1], 2) + "*"
    if kind == "cat":
        body = "".join(_write(m, 1) for m in expr[1])
        return body if level < 2 else "(" + body + ")"
    members = [m for m in expr[1] if m != EPS]
    body = "|".join(_write(m, 0) for m in members)
    if len(members) != len(expr[1]):  # ε fait partie de l'union
        single = len(members) == 1 and members[0][0] == "raw" and len(
            members[0][1]
        ) == 1
        return (body if single else "(" + body + ")") + "?"
    return body if level == 0 else "(" + body + ")"


def _label(expr: Tuple) -> Optional[str]:
    """Étiquette de GNFA : ``None`` pour l'ensemble vide, ``""`` pour ε."""
    return None if expr == EMPTY else _write(expr)


class EliminationMixin(VersRegexMixin):
    """Élimination d'états d'un automate normalisé (et conversion en regex)."""

    def _normalized(self) -> Tuple[List[State], Labels, State, State]:
        """(états, étiquettes, initial, final) de la forme normalisée.

        Un GNFA est déjà normalisé. Pour un DFA ou un NFA, on ajoute un
        état initial et un état final neufs reliés par ε à l'ancien
        initial et aux anciens finals.
        """
        labels: Labels = {}

        def add(source: State, target: State, expr: Tuple) -> None:
            key = (source, target)
            labels[key] = _union(labels.get(key, EMPTY), expr)

        if isinstance(self, GNFA):
            for source, row in self.transitions.items():
                for target, text in row.items():
                    if text is not None:
                        add(source, target, EPS if text == "" else _sym(text))
            states = sorted(self.states, key=repr)
            return states, labels, self.initial_state, self.final_state
        bad = sorted(s for s in self.input_symbols if set(s) & SPECIAL)
        if bad:
            raise ValueError(f"Symboles réservés aux expressions : {bad}")
        for source, label, target in self._edges():
            add(source, target, EPS if label == EPSILON else _sym(label))
        names = set(self.states)
        start, accept = "start", "accept"
        while start in names:
            start += "'"
        while accept in names | {start}:
            accept += "'"
        add(start, self.initial_state, EPS)
        for state in self.final_states:
            add(state, accept, EPS)
        states = sorted(names, key=repr) + [start, accept]
        return states, labels, start, accept

    def _build(
        self,
        states: Iterable[State],
        labels: Labels,
        initial: State,
        final: State,
    ) -> "EliminationMixin":
        from .. import ExtendedGNFA  # import local : évite un cycle

        states = list(states)
        return ExtendedGNFA(
            states=set(states),
            input_symbols=set(self.input_symbols),
            transitions={
                p: {
                    q: _label(labels.get((p, q), EMPTY))
                    for q in states
                    if q != initial
                }
                for p in states
                if p != final
            },
            initial_state=initial,
            final_state=final,
        )

    @staticmethod
    def _eliminate(labels: Labels, state: State) -> Labels:
        """Nouvelles étiquettes après suppression de ``state``."""
        loop = _star(labels.get((state, state), EMPTY))
        incoming = {
            p: e for (p, q), e in labels.items() if q == state and p != state
        }
        outgoing = {
            q: e for (p, q), e in labels.items() if p == state and q != state
        }
        result = {
            key: e for key, e in labels.items() if state not in key
        }
        for p, before in sorted(incoming.items(), key=repr):
            for q, after in sorted(outgoing.items(), key=repr):
                result[(p, q)] = _union(
                    result.get((p, q), EMPTY), _cat(before, loop, after)
                )
        return result

    def eliminate_state(self, state: State) -> "EliminationMixin":
        """Éliminer un état intermédiaire d'un automate normalisé (n°39).

        Un GNFA est utilisé tel quel ; un DFA ou un NFA est d'abord
        normalisé (nouvel état initial ``start`` et nouvel état final
        ``accept``, reliés par ε), de sorte que ses anciens état initial
        et états finals deviennent éliminables. Pour tout couple (p, q)
        d'états restants, l'étiquette devient
        ``R(p,q) | R(p,s) R(s,s)* R(s,q)``.

        Parameters
        ----------
        state : état à supprimer.

        Returns
        -------
        EliminationMixin
            Nouveau GNFA sans ``state``, de même langage.

        Raises
        ------
        ValueError
            Si ``state`` est inconnu, ou est l'état initial ou final du
            GNFA normalisé.

        Complexity
        ----------
        O(|Q|²) opérations sur des expressions.

        References
        ----------
        Hopcroft, Motwani & Ullman, section sur la conversion d'un
        automate en expression régulière.
        """
        states, labels, initial, final = self._normalized()
        if state not in states:
            raise ValueError(f"État inconnu : {state!r}")
        if state in (initial, final):
            raise ValueError("L'état initial ou final ne s'élimine pas.")
        remaining = [q for q in states if q != state]
        return self._build(
            remaining, self._eliminate(labels, state), initial, final
        )

    def eliminate_states(
        self, order: Optional[Iterable[State]] = None
    ) -> "EliminationMixin":
        """Éliminer plusieurs états l'un après l'autre (n°39).

        Parameters
        ----------
        order : états à supprimer, dans l'ordre. Par défaut, tous les
            états intermédiaires, en commençant à chaque étape par celui
            qui crée le moins de nouvelles arêtes (entrées × sorties).

        Returns
        -------
        EliminationMixin
            Nouveau GNFA ; sans ``order``, il ne garde que l'état initial
            et l'état final, et l'étiquette qui les relie décrit le
            langage.

        Complexity
        ----------
        O(|Q|³) opérations sur des expressions.

        References
        ----------
        Hopcroft, Motwani & Ullman.
        """
        states, labels, initial, final = self._normalized()
        remaining = [q for q in states if q not in (initial, final)]
        if order is None:
            sequence = None
        else:
            sequence = list(order)
            for state in sequence:
                if state not in remaining:
                    raise ValueError(f"État non éliminable : {state!r}")
            if len(set(sequence)) != len(sequence):
                raise ValueError("État répété dans l'ordre d'élimination.")
        current = list(states)
        while sequence if sequence is not None else remaining:
            if sequence is not None:
                state = sequence.pop(0)
            else:
                def cost(q: State) -> Tuple[int, str]:
                    ins = sum(1 for (p, r) in labels if r == q and p != q)
                    outs = sum(1 for (p, r) in labels if p == q and r != q)
                    return ins * outs, repr(q)

                state = min(remaining, key=cost)
            if state in remaining:
                remaining.remove(state)
            labels = self._eliminate(labels, state)
            current.remove(state)
        return self._build(current, labels, initial, final)
