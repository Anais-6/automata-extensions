"""Automates d'exemple et références indépendantes, partagés par les tests.

Les références (``reference_accepts``, ``closure_reference``) sont écrites
sans utiliser le code testé.
"""

import itertools
import random

from automata_extensions.fa import ExtendedDFA, ExtendedGNFA, ExtendedNFA


def dfa(transitions, finals, initial="0", symbols="ab"):
    """DFA éventuellement incomplet."""
    return ExtendedDFA(
        states=set(transitions),
        input_symbols=set(symbols),
        transitions=transitions,
        initial_state=initial,
        final_states=set(finals),
        allow_partial=True,
    )


def nfa(transitions, states, finals, initial="0", symbols="ab"):
    """NFA avec ε-transitions possibles (clé "")."""
    return ExtendedNFA(
        states=set(states),
        input_symbols=set(symbols),
        transitions=transitions,
        initial_state=initial,
        final_states=set(finals),
    )


def gnfa(labels, inner=()):
    """GNFA : ``labels`` associe (source, cible) à une expression."""
    states = {"i", "f", *inner}
    return ExtendedGNFA(
        states=states,
        input_symbols={"a", "b"},
        transitions={
            p: {q: labels.get((p, q)) for q in states if q != "i"}
            for p in states
            if p != "f"
        },
        initial_state="i",
        final_state="f",
    )


def line():
    """0 -a-> 1 -b-> 2, final 2 : langage {ab}."""
    return dfa({"0": {"a": "1"}, "1": {"b": "2"}, "2": {}}, {"2"})


def loop():
    """Un état avec boucle : langage a*."""
    return dfa({"0": {"a": "0"}}, {"0"})


def single():
    """Un seul état, sans transition ni état final : langage vide."""
    return dfa({"0": {}}, set())


def single_final():
    """Un seul état final, sans transition : langage {ε}."""
    return dfa({"0": {}}, {"0"})


def messy():
    """Langage {a} ; "p" est un puits, "x" est inaccessible."""
    return dfa(
        {
            "0": {"a": "1", "b": "p"},
            "1": {},
            "p": {"a": "p"},
            "x": {"a": "1"},
        },
        {"1"},
    )


def even():
    """Langage (aa)*."""
    return dfa({"0": {"a": "1"}, "1": {"a": "0"}}, {"0"})


def twin():
    """Cycles {0,1} puis {2,3}, final 3 : a(aa)*ba(aa)*."""
    return dfa(
        {
            "0": {"a": "1"},
            "1": {"a": "0", "b": "2"},
            "2": {"a": "3"},
            "3": {"a": "2"},
        },
        {"3"},
    )


def diamond():
    """Deux chemins vers 3 : langage {aa, ba}."""
    return dfa(
        {
            "0": {"a": "1", "b": "2"},
            "1": {"a": "3"},
            "2": {"a": "3"},
            "3": {},
        },
        {"3"},
    )


def eps():
    """ε-cycle 0 <-> 1 puis 1 -a-> 2 ; "3" inaccessible : langage {a}."""
    return nfa(
        {"0": {"": {"1"}}, "1": {"": {"0"}, "a": {"2"}}},
        {"0", "1", "2", "3"},
        {"2"},
    )


def nondet():
    """0 -a-> {0, 1}, final 1 : langage a+."""
    return nfa({"0": {"a": {"0", "1"}}}, {"0", "1"}, {"1"})


def gn():
    """GNFA i -a-> m, m -b-> m, m -ε-> f, i -b-> d : langage ab*."""
    return gnfa(
        {("i", "m"): "a", ("m", "m"): "b", ("m", "f"): "", ("i", "d"): "b"},
        inner=("m", "d"),
    )


def chain(size):
    """Chaîne 0 -a-> 1 -a-> ... sans cycle, dernier état final."""
    return dfa(
        {str(i): ({"a": str(i + 1)} if i < size - 1 else {})
         for i in range(size)},
        {str(size - 1)},
    )


def reference_accepts(automaton, word):
    """Simulation indépendante (DFA et NFA) pour vérifier les langages."""
    is_nfa = isinstance(automaton, ExtendedNFA)

    def closure(states):
        seen, stack = set(states), list(states)
        while stack:
            q = stack.pop()
            targets = automaton.transitions.get(q, {}).get("", ()) \
                if is_nfa else ()
            for t in targets:
                if t not in seen:
                    seen.add(t)
                    stack.append(t)
        return seen

    current = closure({automaton.initial_state})
    for symbol in word:
        nxt = set()
        for q in current:
            target = automaton.transitions.get(q, {}).get(symbol)
            if target is None:
                continue
            nxt |= set(target) if is_nfa else {target}
        current = closure(nxt)
    return bool(current & set(automaton.final_states))


def all_words(length=5):
    """Tous les mots sur {a, b} jusqu'à une longueur donnée."""
    for size in range(length + 1):
        for letters in itertools.product("ab", repeat=size):
            yield "".join(letters)


def random_automaton(rng, deterministic):
    """Automate aléatoire de 1 à 5 états."""
    states = [str(i) for i in range(rng.randint(1, 5))]
    table = {q: {} for q in states}
    for q in states:
        for symbol in ("a", "b") if deterministic else ("a", "b", ""):
            if rng.random() < 0.6:
                table[q][symbol] = (
                    rng.choice(states)
                    if deterministic
                    else set(rng.sample(states, rng.randint(1, len(states))))
                )
    finals = {q for q in states if rng.random() < 0.4}
    if deterministic:
        return dfa(table, finals)
    return nfa(table, states, finals)


def random_automata(count=150, seed=2026):
    """Jeu reproductible d'automates aléatoires (DFA puis NFA)."""
    rng = random.Random(seed)
    return [random_automaton(rng, i % 2 == 0) for i in range(count)]


def closure_reference(automaton):
    """Accessibilité par fermeture transitive naïve (Warshall)."""
    states = list(automaton.states)
    reach = {(p, q): p == q for p in states for q in states}
    for p, _, q in automaton._edges():
        reach[(p, q)] = True
    for k in states:
        for p in states:
            for q in states:
                if reach[(p, k)] and reach[(k, q)]:
                    reach[(p, q)] = True
    return reach


def has_nontrivial_path(automaton, reach, source, target):
    """Chemin d'au moins une arête de ``source`` à ``target``."""
    return any(
        p == source and reach[(q, target)]
        for p, _, q in automaton._edges()
    )


def ref_lang(automaton, length=5):
    """Mots acceptés jusqu'à une longueur donnée (référence indépendante)."""
    if isinstance(automaton, ExtendedGNFA):
        return frozenset(w for w in all_words(length) if automaton.accepts(w))
    return frozenset(
        w for w in all_words(length) if reference_accepts(automaton, w)
    )


def run_from(machine, state, word):
    """Lecture d'un mot par un DFA depuis un état donné (partiel permis)."""
    current = state
    for symbol in word:
        row = machine.transitions.get(current, {})
        if symbol not in row:
            return False
        current = row[symbol]
    return current in machine.final_states


def rename(machine, mapping):
    """Copie de l'automate dont les états sont renommés par ``mapping``."""
    if isinstance(machine, ExtendedGNFA):
        return ExtendedGNFA(
            states={mapping[q] for q in machine.states},
            input_symbols=set(machine.input_symbols),
            transitions={
                mapping[p]: {mapping[q]: lab for q, lab in row.items()}
                for p, row in machine.transitions.items()
            },
            initial_state=mapping[machine.initial_state],
            final_state=mapping[machine.final_state],
        )
    if isinstance(machine, ExtendedNFA):
        return ExtendedNFA(
            states={mapping[q] for q in machine.states},
            input_symbols=set(machine.input_symbols),
            transitions={
                mapping[p]: {
                    a: {mapping[t] for t in targets}
                    for a, targets in row.items()
                }
                for p, row in machine.transitions.items()
            },
            initial_state=mapping[machine.initial_state],
            final_states={mapping[q] for q in machine.final_states},
        )
    return ExtendedDFA(
        states={mapping[q] for q in machine.states},
        input_symbols=set(machine.input_symbols),
        transitions={
            mapping[p]: {a: mapping[t] for a, t in row.items()}
            for p, row in machine.transitions.items()
        },
        initial_state=mapping[machine.initial_state],
        final_states={mapping[q] for q in machine.final_states},
        allow_partial=True,
    )


def shuffled_names(machine, rng):
    """Renommage aléatoire des états (l'automate reste isomorphe)."""
    states = sorted(machine.states, key=repr)
    names = [f"s{i}" for i in range(len(states))]
    rng.shuffle(names)
    return rename(machine, dict(zip(states, names)))


def reference_isomorphic(first, second):
    """Isomorphisme par énumération de toutes les bijections."""
    import itertools

    if (
        set(first.input_symbols) != set(second.input_symbols)
        or len(first.states) != len(second.states)
    ):
        return False
    states = sorted(first.states, key=repr)
    edges2 = set(second._edges())
    for images in itertools.permutations(sorted(second.states, key=repr)):
        m = dict(zip(states, images))
        if m[first.initial_state] != second.initial_state:
            continue
        if {m[q] for q in first._finals()} != set(second._finals()):
            continue
        if {(m[p], a, m[q]) for p, a, q in first._edges()} == edges2:
            return True
    return False
