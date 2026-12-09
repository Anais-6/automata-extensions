"""Morphismes d'automates : fusion et projection (n°61).

Un *morphisme* h de A vers B envoie les états de A sur ceux de B en
respectant la structure : l'état initial va sur l'état initial, chaque
transition p -a-> q devient la transition h(p) -a-> h(q), et les états
finals vont sur des états finals. Il est *strict* quand de plus h(q) est
final seulement si q l'est ; le langage est alors conservé par
l'image réciproque.

Deux constructions en découlent :

* la **fusion** (quotient) identifie des états d'une partition et fournit
  le morphisme canonique vers l'automate quotient ;
* la **projection** efface ou renomme des lettres (morphisme de mots) et
  fournit un ε-NFA reconnaissant l'image du langage.

Les mots sont des chaînes dont chaque symbole est un caractère. Un GNFA
n'est pas accepté : appliquer d'abord ``determinize()``.

Référence : Hopcroft, Motwani et Ullman, *Introduction to Automata
Theory, Languages, and Computation* ; Pin, *Mathematical Foundations of
Automata Theory*.
"""

from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from automata.fa.dfa import DFA
from automata.fa.gnfa import GNFA

State = Any
EPSILON = ""


def _preserved(source: State, label: str, target: State, edges) -> bool:
    """Une arête a pour image une arête ; un ε-bouclage est toujours là."""
    if label == EPSILON and source == target:
        return True
    return (source, label, target) in edges


class MorphismesMixin:
    """Morphismes, quotients et projections d'automates (n°61)."""

    # -- outils -----------------------------------------------------------

    def _plain_view(self):
        """Arêtes, initial, finals d'un DFA ou NFA (pas de GNFA)."""
        if isinstance(self, GNFA):
            raise TypeError(
                "Un GNFA n'a pas de morphisme d'états : appliquez d'abord "
                "determinize()."
            )
        return self._symbol_view()

    def _partition_map(self, partition: Iterable[Iterable[State]]):
        """Associer à chaque état son bloc (frozenset), après contrôle."""
        blocks = []
        owner: Dict[State, frozenset] = {}
        for raw in partition:
            block = frozenset(raw)
            if not block:
                raise ValueError("Un bloc de la partition est vide.")
            for state in block:
                if state not in self.states:
                    raise ValueError(f"État inconnu : {state!r}")
                if state in owner:
                    raise ValueError(f"État dans deux blocs : {state!r}")
                owner[state] = block
            blocks.append(block)
        missing = set(self.states) - set(owner)
        if missing:
            raise ValueError(
                f"États absents de la partition : {sorted(missing, key=repr)}"
            )
        return owner

    # -- morphismes ---------------------------------------------------------

    def is_morphism(
        self,
        other: Any,
        mapping: Mapping[State, State],
        strict: bool = True,
    ) -> bool:
        """Dire si ``mapping`` est un morphisme de cet automate vers other.

        Conditions : ``mapping`` est défini sur tous les états et prend
        ses valeurs parmi ceux de ``other`` ; l'état initial a pour image
        l'état initial ; chaque arête (p, a, q) a pour image une arête
        (h(p), a, h(q)) de ``other`` (ε compris ; une ε-arête dont les
        deux extrémités ont la même image est toujours acceptée) ;
        l'image d'un final est un final. Avec ``strict``, l'image d'un
        non-final est aussi un non-final.

        Returns
        -------
        bool

        Raises
        ------
        TypeError
            Si l'un des automates est un GNFA.

        Complexity
        ----------
        O(|E| + |Q|).

        References
        ----------
        Hopcroft, Motwani & Ullman, section 4.4 (équivalence d'états).
        """
        edges, initial, finals = self._plain_view()
        o_edges, o_initial, o_finals = other._plain_view()
        if set(mapping) < set(self.states):
            return False
        if any(mapping[q] not in other.states for q in self.states):
            return False
        if mapping[initial] != o_initial:
            return False
        o_set = set(o_edges)
        if any(
            not _preserved(mapping[p], a, mapping[q], o_set)
            for p, a, q in edges
        ):
            return False
        for state in self.states:
            image_final = mapping[state] in o_finals
            if state in finals and not image_final:
                return False
            if strict and image_final and state not in finals:
                return False
        return True

    def find_morphism(
        self, other: Any, strict: bool = True
    ) -> Optional[Dict[State, State]]:
        """Chercher un morphisme de cet automate vers ``other``.

        Les états sont affectés en largeur depuis l'état initial, chacun
        à un état de ``other`` (par ordre de ``repr``) compatible avec
        tout ce qui est déjà affecté ; retour arrière en cas d'impasse.
        Pour un DFA dont tous les états sont accessibles, le premier
        choix est forcé : il y a au plus un morphisme.

        Returns
        -------
        dict or None
            Le premier morphisme trouvé, ou None s'il n'y en a pas.

        Raises
        ------
        TypeError
            Si l'un des automates est un GNFA.

        Complexity
        ----------
        O(|Q|·|Q'|·|E|) pour un DFA accessible ; exponentielle dans le
        pire cas (NFA, états inaccessibles).
        """
        edges, initial, finals = self._plain_view()
        o_edges, o_initial, o_finals = other._plain_view()
        o_set = set(o_edges)
        targets = sorted(other.states, key=repr)

        order: List[State] = [initial]
        seen = {initial}
        succ: Dict[State, List[State]] = {}
        for p, _, q in sorted(edges, key=repr):
            succ.setdefault(p, []).append(q)
        for state in order:
            for nxt in succ.get(state, []):
                if nxt not in seen:
                    seen.add(nxt)
                    order.append(nxt)
        order += [q for q in sorted(self.states, key=repr) if q not in seen]

        incident: Dict[State, List[Tuple[State, str, State]]] = {}
        for edge in edges:
            incident.setdefault(edge[0], []).append(edge)
            incident.setdefault(edge[2], []).append(edge)

        image: Dict[State, State] = {}

        def consistent(state: State, candidate: State) -> bool:
            if state == initial and candidate != o_initial:
                return False
            is_final = candidate in o_finals
            if state in finals and not is_final:
                return False
            if strict and is_final and state not in finals:
                return False
            image[state] = candidate
            for p, a, q in incident.get(state, []):
                if p in image and q in image:
                    if not _preserved(image[p], a, image[q], o_set):
                        del image[state]
                        return False
            del image[state]
            return True

        def search(position: int) -> bool:
            if position == len(order):
                return True
            state = order[position]
            for candidate in targets:
                if consistent(state, candidate):
                    image[state] = candidate
                    if search(position + 1):
                        return True
                    del image[state]
            return False

        return dict(image) if search(0) else None

    # -- fusion -------------------------------------------------------------

    def quotient(
        self,
        partition: Iterable[Iterable[State]],
        strict: bool = True,
        rename: bool = False,
    ) -> Tuple[Any, Dict[State, State]]:
        """Fusionner les états de chaque bloc d'une partition (n°61).

        Les arêtes sont les images des arêtes. Chaque bloc devient un
        état (le ``frozenset`` de ses membres, ou un entier avec
        ``rename``). Pour un DFA, la partition doit être compatible avec
        les transitions : deux états d'un même bloc qui lisent a vont
        dans un même bloc. Avec ``strict``, un bloc ne mélange pas
        finals et non-finals : l'application canonique est alors un
        morphisme strict, et le langage d'un DFA est conservé. Sans
        ``strict``, un bloc est final s'il contient un final, et le
        langage peut grandir.

        Parameters
        ----------
        partition : blocs disjoints dont la réunion est ``states``.
        strict : refuser les blocs qui mélangent finals et non-finals.
        rename : numéroter les blocs 0, 1, 2… (ordre des états triés).

        Returns
        -------
        tuple
            (automate quotient, application canonique état -> bloc). Un
            DFA donne un ExtendedDFA, sinon un ExtendedNFA.

        Raises
        ------
        ValueError
            Partition invalide, bloc mixte avec ``strict``, ou DFA dont
            la partition n'est pas compatible avec les transitions.
        TypeError
            Pour un GNFA.

        Complexity
        ----------
        O(|Q| + |E|).

        References
        ----------
        Hopcroft, Motwani & Ullman, section 4.4.
        """
        from ..dfa import ExtendedDFA
        from ..nfa import ExtendedNFA

        edges, initial, finals = self._plain_view()
        owner = self._partition_map(partition)
        if strict:
            for block in set(owner.values()):
                if len(block & finals) not in (0, len(block)):
                    raise ValueError(
                        "Un bloc mélange états finals et non finals."
                    )
        name: Dict[State, State] = dict(owner)
        if rename:
            number: Dict[frozenset, int] = {}
            for state in sorted(self.states, key=repr):
                number.setdefault(owner[state], len(number))
            name = {q: number[owner[q]] for q in self.states}
        new_states = set(name.values())
        new_finals = {name[q] for q in finals}
        new_edges = {(name[p], a, name[q]) for p, a, q in edges}

        if isinstance(self, DFA):
            table: Dict[State, Dict[str, State]] = {s: {} for s in new_states}
            for p, a, q in new_edges:
                if a in table[p] and table[p][a] != q:
                    raise ValueError(
                        "Partition incompatible avec les transitions."
                    )
                table[p][a] = q
            result = ExtendedDFA(
                states=new_states,
                input_symbols=set(self.input_symbols),
                transitions=table,
                initial_state=name[initial],
                final_states=new_finals,
                allow_partial=True,
            )
        else:
            nfa_table: Dict[State, Dict[str, Set[State]]] = {
                s: {} for s in new_states
            }
            for p, a, q in new_edges:
                if a == EPSILON and p == q:
                    continue
                nfa_table[p].setdefault(a, set()).add(q)
            result = ExtendedNFA(
                states=new_states,
                input_symbols=set(self.input_symbols),
                transitions=nfa_table,
                initial_state=name[initial],
                final_states=new_finals,
            )
        return result, name

    def merge_states(
        self,
        states: Iterable[State],
        close: bool = True,
        strict: bool = False,
        rename: bool = False,
    ) -> Tuple[Any, Dict[State, State]]:
        """Fusionner un groupe d'états (n°61).

        Pour un DFA avec ``close``, la fusion est propagée : si p et q
        sont fusionnés, leurs successeurs par une même lettre le sont
        aussi, jusqu'à obtenir la plus petite partition compatible
        contenant le groupe (union-find, point fixe). Les autres états
        restent seuls dans leur bloc.

        Returns
        -------
        tuple
            Voir ``quotient`` (``strict`` y est faux par défaut : fusionner
            des états quelconques change en général le langage).

        Raises
        ------
        ValueError
            Groupe vide ou état inconnu ; partition incompatible si
            ``close`` est faux pour un DFA ; bloc mixte si ``strict``.

        Complexity
        ----------
        O(|Q| · |E|) dans le pire cas pour la fermeture.
        """
        group = set(states)
        if not group:
            raise ValueError("Aucun état à fusionner.")
        unknown = group - set(self.states)
        if unknown:
            raise ValueError(
                f"État inconnu : {sorted(unknown, key=repr)[0]!r}"
            )
        edges, _, _ = self._plain_view()
        parent: Dict[State, State] = {q: q for q in self.states}

        def find(x: State) -> State:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: State, y: State) -> bool:
            rx, ry = find(x), find(y)
            if rx == ry:
                return False
            parent[ry] = rx
            return True

        leader = sorted(group, key=repr)[0]
        for state in group:
            union(leader, state)
        if close and isinstance(self, DFA):
            changed = True
            while changed:
                changed = False
                seen: Dict[Tuple[State, str], State] = {}
                for p, a, q in sorted(edges, key=repr):
                    key = (find(p), a)
                    if key in seen:
                        changed |= union(seen[key], q)
                    else:
                        seen[key] = q
        blocks: Dict[State, Set[State]] = {}
        for state in self.states:
            blocks.setdefault(find(state), set()).add(state)
        return self.quotient(blocks.values(), strict=strict, rename=rename)

    # -- projection ---------------------------------------------------------

    def homomorphic_image(
        self,
        images: Mapping[str, str],
        alphabet: Optional[Iterable[str]] = None,
    ):
        """Image du langage par un morphisme de mots (n°61).

        Chaque lettre a est remplacée par le mot ``images[a]`` (la chaîne
        vide efface la lettre). Chaque transition p -a-> q est remplacée
        par un chemin étiqueté ``images[a]`` (ε si le mot est vide), avec
        des états intermédiaires frais : l'automate obtenu reconnaît
        {h(w) : w ∈ L}.

        Parameters
        ----------
        images : image de chaque lettre de l'alphabet.
        alphabet : alphabet du résultat ; par défaut, les lettres des
            images.

        Returns
        -------
        ExtendedNFA
            ε-NFA ; les états d'origine sont conservés.

        Raises
        ------
        ValueError
            Lettre sans image, image qui n'est pas une chaîne, ou lettre
            d'une image absente de ``alphabet``.
        TypeError
            Pour un GNFA.

        Complexity
        ----------
        O(|E| · k) si les images ont au plus k lettres.

        References
        ----------
        Hopcroft, Motwani & Ullman, section 4.2.3 (homomorphismes).
        """
        from ..nfa import ExtendedNFA

        edges, initial, finals = self._plain_view()
        for letter in self.input_symbols:
            if letter not in images:
                raise ValueError(f"Lettre sans image : {letter!r}")
        if any(not isinstance(images[a], str) for a in self.input_symbols):
            raise ValueError("Les images doivent être des chaînes.")
        used = {c for a in self.input_symbols for c in images[a]}
        target_alphabet = set(used if alphabet is None else alphabet)
        if not used <= target_alphabet:
            raise ValueError(
                f"Lettre hors de l'alphabet : {sorted(used - target_alphabet)}"
            )

        states: Set[State] = set(self.states)
        table: Dict[State, Dict[str, Set[State]]] = {}
        counter = 0

        def fresh() -> State:
            nonlocal counter
            while ("hom", counter) in states:
                counter += 1
            state = ("hom", counter)
            counter += 1
            states.add(state)
            return state

        def add(p: State, a: str, q: State) -> None:
            table.setdefault(p, {}).setdefault(a, set()).add(q)

        for p, a, q in sorted(edges, key=repr):
            word = EPSILON if a == EPSILON else images[a]
            if len(word) <= 1:
                add(p, word, q)
                continue
            current = p
            for letter in word[:-1]:
                step = fresh()
                add(current, letter, step)
                current = step
            add(current, word[-1], q)
        for state in states:
            table.setdefault(state, {})
        return ExtendedNFA(
            states=states,
            input_symbols=target_alphabet,
            transitions=table,
            initial_state=initial,
            final_states=set(finals),
        )

    def project(self, keep: Iterable[str]):
        """Projection sur un sous-alphabet : effacer les autres lettres.

        Cas particulier de ``homomorphic_image`` (lettres gardées
        inchangées, les autres effacées) ; le résultat reconnaît les
        mots de L privés de leurs lettres hors de ``keep``.

        Returns
        -------
        ExtendedNFA
            ε-NFA sur l'alphabet ``keep``.

        Raises
        ------
        ValueError
            Si ``keep`` contient une lettre hors de l'alphabet.

        Complexity
        ----------
        O(|E|).
        """
        kept = set(keep)
        outside = kept - set(self.input_symbols)
        if outside:
            raise ValueError(
                f"Lettre hors de l'alphabet : {sorted(outside)[0]!r}"
            )
        images = {a: (a if a in kept else "") for a in self.input_symbols}
        return self.homomorphic_image(images, alphabet=kept)
