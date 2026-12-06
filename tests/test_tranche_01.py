"""Tranche 1 : algorithmes n°1 à 10, au moins 15 tests chacun."""

import itertools
import random

import pytest

from automata_extensions.fa import ExtendedDFA, ExtendedGNFA, ExtendedNFA


# ---------------------------------------------------------------------------
# Fabriques d'automates
# ---------------------------------------------------------------------------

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
    """0 -a-> 1 -b-> 2, final 2."""
    return dfa({"0": {"a": "1"}, "1": {"b": "2"}, "2": {}}, {"2"})


def loop():
    """Un état avec boucle, langage a*."""
    return dfa({"0": {"a": "0"}}, {"0"})


def single():
    """Un seul état, aucune transition, aucun état final."""
    return dfa({"0": {}}, set())


def single_final():
    """Un seul état, final : langage {ε}."""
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
    """Deux cycles reliés : {0,1} -> {2,3}, final 3."""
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
    """Deux chemins vers 3 : 0->1->3 et 0->2->3."""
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
    """ε-cycle 0 <-> 1, puis 1 -a-> 2 ; "3" est inaccessible."""
    return nfa(
        {"0": {"": {"1"}}, "1": {"": {"0"}, "a": {"2"}}},
        {"0", "1", "2", "3"},
        {"2"},
    )


def nondet():
    """0 -a-> {0, 1}, final 1."""
    return nfa({"0": {"a": {"0", "1"}}}, {"0", "1"}, {"1"})


def gn():
    """GNFA i -a-> m, m -b-> m, m -ε-> f ; "d" est un état mort."""
    return gnfa(
        {("i", "m"): "a", ("m", "m"): "b", ("m", "f"): "", ("i", "d"): "b"},
        inner=("m", "d"),
    )


def reference_accepts(automaton, word):
    """Simulation indépendante (DFA et NFA) pour vérifier les langages."""
    def closure(states):
        seen, stack = set(states), list(states)
        while stack:
            q = stack.pop()
            row = automaton.transitions.get(q, {})
            targets = row.get("", ()) if isinstance(automaton, ExtendedNFA) \
                else ()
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
            if isinstance(automaton, ExtendedNFA):
                nxt |= set(target)
            else:
                nxt.add(target)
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


def random_automata(count=150):
    """Jeu reproductible d'automates aléatoires (DFA puis NFA)."""
    rng = random.Random(2026)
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


# ---------------------------------------------------------------------------
# 1. DFS (itératif et récursif)
# ---------------------------------------------------------------------------

def test_01_line_order():
    assert line().dfs() == ("0", "1", "2")


def test_01_recursive_line_order():
    assert line().dfs_recursive() == ("0", "1", "2")


def test_01_single_state():
    assert single().dfs() == ("0",)


def test_01_recursive_single_state():
    assert single().dfs_recursive() == ("0",)


def test_01_self_loop_visited_once():
    assert loop().dfs() == ("0",)


def test_01_goes_deep_before_wide():
    assert diamond().dfs() == ("0", "1", "3", "2")


def test_01_from_given_state():
    assert messy().dfs("x") == ("x", "1")


def test_01_unreachable_not_visited():
    assert "x" not in messy().dfs()


def test_01_epsilon_cycle_terminates():
    assert eps().dfs() == ("0", "1", "2")


def test_01_nondeterministic():
    assert nondet().dfs() == ("0", "1")


def test_01_gnfa_ignores_missing_edges():
    assert gn().dfs() == ("i", "m", "f", "d")


def test_01_unknown_start_raises():
    with pytest.raises(ValueError):
        line().dfs("zz")


def test_01_recursive_unknown_start_raises():
    with pytest.raises(ValueError):
        line().dfs_recursive("zz")


def test_01_both_versions_agree_on_samples():
    for machine in (line(), messy(), twin(), diamond(), eps(), gn()):
        assert machine.dfs() == machine.dfs_recursive()


def test_01_both_versions_agree_on_random_automata():
    for machine in random_automata():
        assert machine.dfs() == machine.dfs_recursive()


def test_01_long_chain_iterative():
    size = 4000
    chain = dfa(
        {str(i): ({"a": str(i + 1)} if i < size - 1 else {})
         for i in range(size)},
        {str(size - 1)},
    )
    assert len(chain.dfs()) == size


def test_01_does_not_modify_automaton():
    machine = messy()
    before = (set(machine.states), dict(machine.transitions))
    machine.dfs()
    assert (set(machine.states), dict(machine.transitions)) == before


# ---------------------------------------------------------------------------
# 2. BFS
# ---------------------------------------------------------------------------

def test_02_line_order():
    assert line().bfs() == ("0", "1", "2")


def test_02_levels_before_depth():
    assert diamond().bfs() == ("0", "1", "2", "3")


def test_02_single_state():
    assert single().bfs() == ("0",)


def test_02_self_loop():
    assert loop().bfs() == ("0",)


def test_02_from_given_state():
    assert messy().bfs("x") == ("x", "1")


def test_02_unreachable_not_visited():
    assert set(messy().bfs()) == {"0", "1", "p"}


def test_02_epsilon_cycle():
    assert eps().bfs() == ("0", "1", "2")


def test_02_nondeterministic():
    assert nondet().bfs() == ("0", "1")


def test_02_gnfa():
    assert gn().bfs() == ("i", "m", "d", "f")


def test_02_unknown_start_raises():
    with pytest.raises(ValueError):
        line().bfs("zz")


def test_02_no_duplicates():
    for machine in random_automata():
        order = machine.bfs()
        assert len(order) == len(set(order))


def test_02_same_set_as_dfs():
    for machine in random_automata():
        assert set(machine.bfs()) == set(machine.dfs())


def test_02_starts_with_start_state():
    for machine in random_automata(40):
        assert machine.bfs()[0] == machine.initial_state


def test_02_distances_never_decrease():
    machine = twin()
    order = machine.bfs()
    assert order == ("0", "1", "2", "3")


def test_02_long_chain():
    size = 4000
    chain = dfa(
        {str(i): ({"a": str(i + 1)} if i < size - 1 else {})
         for i in range(size)},
        {str(size - 1)},
    )
    assert chain.bfs()[-1] == str(size - 1)


def test_02_does_not_modify_automaton():
    machine = diamond()
    before = (set(machine.states), dict(machine.transitions))
    machine.bfs()
    assert (set(machine.states), dict(machine.transitions)) == before


# ---------------------------------------------------------------------------
# 3. États accessibles
# ---------------------------------------------------------------------------

def test_03_all_accessible():
    assert line().accessible_states() == {"0", "1", "2"}


def test_03_excludes_unreachable():
    assert messy().accessible_states() == {"0", "1", "p"}


def test_03_single_state():
    assert single().accessible_states() == {"0"}


def test_03_returns_frozenset():
    assert isinstance(line().accessible_states(), frozenset)


def test_03_always_contains_initial():
    for machine in random_automata():
        assert machine.initial_state in machine.accessible_states()


def test_03_subset_of_states():
    for machine in random_automata():
        assert machine.accessible_states() <= frozenset(machine.states)


def test_03_epsilon_automaton():
    assert eps().accessible_states() == {"0", "1", "2"}


def test_03_nondeterministic():
    assert nondet().accessible_states() == {"0", "1"}


def test_03_gnfa_with_dead_state():
    assert gn().accessible_states() == {"i", "m", "f", "d"}


def test_03_gnfa_without_any_edge():
    assert gnfa({}).accessible_states() == {"i"}


def test_03_final_state_unreachable():
    assert dfa({"0": {}, "1": {}}, {"1"}).accessible_states() == {"0"}


def test_03_matches_transitive_closure():
    for machine in random_automata():
        reach = closure_reference(machine)
        expected = {
            q for q in machine.states if reach[(machine.initial_state, q)]
        }
        assert machine.accessible_states() == expected


def test_03_closed_under_transitions():
    for machine in random_automata():
        accessible = machine.accessible_states()
        for p, _, q in machine._edges():
            if p in accessible:
                assert q in accessible


def test_03_idempotent_on_trim():
    for machine in random_automata(60):
        trimmed = machine.trim()
        assert trimmed.accessible_states() == frozenset(trimmed.states)


def test_03_does_not_modify_automaton():
    machine = messy()
    machine.accessible_states()
    assert machine.states == {"0", "1", "p", "x"}


# ---------------------------------------------------------------------------
# 4. Test d'accessibilité
# ---------------------------------------------------------------------------

def test_04_initial_state():
    assert single().is_accessible("0")


def test_04_reachable_state():
    assert line().is_accessible("2")


def test_04_unreachable_state():
    assert not messy().is_accessible("x")


def test_04_sink_is_accessible():
    assert messy().is_accessible("p")


def test_04_unknown_state_raises():
    with pytest.raises(ValueError):
        line().is_accessible("zz")


def test_04_none_is_unknown():
    with pytest.raises(ValueError):
        line().is_accessible(None)


def test_04_returns_bool():
    assert line().is_accessible("1") is True
    assert messy().is_accessible("x") is False


def test_04_epsilon_state_inaccessible():
    assert not eps().is_accessible("3")


def test_04_epsilon_state_accessible():
    assert eps().is_accessible("2")


def test_04_nondeterministic():
    assert nondet().is_accessible("1")


def test_04_gnfa_final_state():
    assert gn().is_accessible("f")


def test_04_gnfa_isolated():
    assert not gnfa({}).is_accessible("f")


def test_04_consistent_with_accessible_states():
    for machine in random_automata(60):
        accessible = machine.accessible_states()
        for q in machine.states:
            assert machine.is_accessible(q) == (q in accessible)


def test_04_integer_states():
    machine = dfa({0: {"a": 1}, 1: {}}, {1}, initial=0)
    assert machine.is_accessible(1)


def test_04_tuple_states():
    machine = dfa({(0, 0): {"a": (1, 1)}, (1, 1): {}}, {(1, 1)},
                  initial=(0, 0))
    assert machine.is_accessible((1, 1))


# ---------------------------------------------------------------------------
# 5. États coaccessibles
# ---------------------------------------------------------------------------

def test_05_line():
    assert line().coaccessible_states() == {"0", "1", "2"}


def test_05_excludes_sink():
    assert messy().coaccessible_states() == {"0", "1", "x"}


def test_05_no_final_state():
    assert single().coaccessible_states() == frozenset()


def test_05_final_state_alone():
    assert single_final().coaccessible_states() == {"0"}


def test_05_returns_frozenset():
    assert isinstance(line().coaccessible_states(), frozenset)


def test_05_contains_all_finals():
    for machine in random_automata():
        assert set(machine._finals()) <= machine.coaccessible_states()


def test_05_subset_of_states():
    for machine in random_automata():
        assert machine.coaccessible_states() <= frozenset(machine.states)


def test_05_inaccessible_states_may_be_coaccessible():
    assert "x" in messy().coaccessible_states()


def test_05_epsilon_automaton():
    assert eps().coaccessible_states() == {"0", "1", "2"}


def test_05_nondeterministic():
    assert nondet().coaccessible_states() == {"0", "1"}


def test_05_gnfa_dead_state():
    assert gn().coaccessible_states() == {"i", "m", "f"}


def test_05_gnfa_without_edge():
    assert gnfa({}).coaccessible_states() == {"f"}


def test_05_matches_transitive_closure():
    for machine in random_automata():
        reach = closure_reference(machine)
        finals = machine._finals()
        expected = {
            q for q in machine.states if any(reach[(q, f)] for f in finals)
        }
        assert machine.coaccessible_states() == expected


def test_05_closed_under_predecessors():
    for machine in random_automata():
        coaccessible = machine.coaccessible_states()
        for p, _, q in machine._edges():
            if q in coaccessible:
                assert p in coaccessible


def test_05_does_not_modify_automaton():
    machine = messy()
    machine.coaccessible_states()
    assert machine.states == {"0", "1", "p", "x"}


# ---------------------------------------------------------------------------
# 6. Test de coaccessibilité
# ---------------------------------------------------------------------------

def test_06_final_state():
    assert line().is_coaccessible("2")


def test_06_initial_state_of_line():
    assert line().is_coaccessible("0")


def test_06_sink():
    assert not messy().is_coaccessible("p")


def test_06_inaccessible_but_coaccessible():
    assert messy().is_coaccessible("x")


def test_06_unknown_state_raises():
    with pytest.raises(ValueError):
        line().is_coaccessible("zz")


def test_06_none_is_unknown():
    with pytest.raises(ValueError):
        line().is_coaccessible(None)


def test_06_returns_bool():
    assert line().is_coaccessible("0") is True
    assert messy().is_coaccessible("p") is False


def test_06_no_final_state():
    assert not single().is_coaccessible("0")


def test_06_single_final_state():
    assert single_final().is_coaccessible("0")


def test_06_epsilon_automaton():
    assert eps().is_coaccessible("0")
    assert not eps().is_coaccessible("3")


def test_06_nondeterministic():
    assert nondet().is_coaccessible("0")


def test_06_gnfa_dead_state():
    assert not gn().is_coaccessible("d")


def test_06_gnfa_final():
    assert gn().is_coaccessible("f")


def test_06_consistent_with_coaccessible_states():
    for machine in random_automata(60):
        coaccessible = machine.coaccessible_states()
        for q in machine.states:
            assert machine.is_coaccessible(q) == (q in coaccessible)


def test_06_differs_from_accessible():
    machine = messy()
    assert machine.is_accessible("p") and not machine.is_coaccessible("p")
    assert not machine.is_accessible("x") and machine.is_coaccessible("x")


# ---------------------------------------------------------------------------
# 7. États utiles
# ---------------------------------------------------------------------------

def test_07_messy():
    assert messy().useful_states() == {"0", "1"}


def test_07_all_useful():
    assert line().useful_states() == {"0", "1", "2"}


def test_07_empty_language():
    assert single().useful_states() == frozenset()


def test_07_epsilon_language():
    assert single_final().useful_states() == {"0"}


def test_07_returns_frozenset():
    assert isinstance(messy().useful_states(), frozenset)


def test_07_is_intersection():
    for machine in random_automata():
        assert machine.useful_states() == (
            machine.accessible_states() & machine.coaccessible_states()
        )


def test_07_subset_of_accessible():
    for machine in random_automata():
        assert machine.useful_states() <= machine.accessible_states()


def test_07_subset_of_coaccessible():
    for machine in random_automata():
        assert machine.useful_states() <= machine.coaccessible_states()


def test_07_empty_iff_language_empty():
    for machine in random_automata():
        nonempty = any(reference_accepts(machine, w) for w in all_words(6))
        if nonempty:
            assert machine.useful_states()


def test_07_epsilon_automaton():
    assert eps().useful_states() == {"0", "1", "2"}


def test_07_nondeterministic():
    assert nondet().useful_states() == {"0", "1"}


def test_07_gnfa():
    assert gn().useful_states() == {"i", "m", "f"}


def test_07_gnfa_empty_language():
    assert gnfa({}).useful_states() == frozenset()


def test_07_twin():
    assert twin().useful_states() == {"0", "1", "2", "3"}


def test_07_does_not_modify_automaton():
    machine = messy()
    machine.useful_states()
    assert machine.states == {"0", "1", "p", "x"}


# ---------------------------------------------------------------------------
# 8. Émondage
# ---------------------------------------------------------------------------

def test_08_removes_sink_and_inaccessible():
    assert messy().trim().states == {"0", "1"}


def test_08_keeps_trim_automaton():
    assert line().trim().states == {"0", "1", "2"}


def test_08_does_not_modify_original():
    machine = messy()
    machine.trim()
    assert machine.states == {"0", "1", "p", "x"}
    assert "p" in machine.transitions["0"].values()


def test_08_returns_new_object():
    machine = line()
    assert machine.trim() is not machine


def test_08_same_class():
    assert isinstance(messy().trim(), ExtendedDFA)
    assert isinstance(eps().trim(), ExtendedNFA)
    assert isinstance(gn().trim(), ExtendedGNFA)


def test_08_result_is_trim():
    for machine in random_automata():
        assert machine.trim().is_trim()


def test_08_idempotent():
    for machine in random_automata():
        once = machine.trim()
        twice = once.trim()
        assert once.states == twice.states
        assert sorted(once._edges(), key=repr) == sorted(
            twice._edges(), key=repr
        )


def test_08_preserves_language():
    for machine in random_automata(80):
        trimmed = machine.trim()
        for word in all_words(5):
            assert reference_accepts(trimmed, word) == reference_accepts(
                machine, word
            )


def test_08_preserves_initial_state():
    for machine in random_automata():
        assert machine.trim().initial_state == machine.initial_state


def test_08_empty_language_keeps_initial_only():
    assert single().trim().states == {"0"}


def test_08_empty_language_removes_self_loop():
    machine = dfa({"0": {"a": "0"}}, set())
    assert machine.trim().is_trim()
    assert machine.trim()._edges() == []


def test_08_epsilon_language():
    assert single_final().trim().states == {"0"}


def test_08_nfa_removes_unreachable():
    assert eps().trim().states == {"0", "1", "2"}


def test_08_gnfa_removes_dead_state():
    result = gn().trim()
    assert result.states == {"i", "m", "f"}
    assert result.is_trim()


def test_08_gnfa_empty_language():
    result = gnfa({}).trim()
    assert result.states == {"i", "f"}
    assert result.is_trim()


def test_08_gnfa_keeps_labels():
    result = gn().trim()
    assert result.transitions["i"]["m"] == "a"
    assert result.transitions["m"]["m"] == "b"


def test_08_final_states_restricted():
    result = messy().trim()
    assert result.final_states == {"1"}


# ---------------------------------------------------------------------------
# 9. Test émondé
# ---------------------------------------------------------------------------

def test_09_line():
    assert line().is_trim()


def test_09_messy():
    assert not messy().is_trim()


def test_09_single_empty_language():
    assert single().is_trim()


def test_09_single_epsilon_language():
    assert single_final().is_trim()


def test_09_two_states_empty_language():
    assert not dfa({"0": {"a": "1"}, "1": {}}, set()).is_trim()


def test_09_self_loop_empty_language():
    assert not dfa({"0": {"a": "0"}}, set()).is_trim()


def test_09_cycle():
    assert even().is_trim()


def test_09_inaccessible_only():
    assert not dfa({"0": {}, "1": {"a": "0"}}, {"0"}).is_trim()


def test_09_sink_only():
    assert not dfa({"0": {"a": "1"}, "1": {}}, {"0"}).is_trim()


def test_09_returns_bool():
    assert line().is_trim() is True
    assert messy().is_trim() is False


def test_09_trim_result_is_trim():
    for machine in random_automata():
        assert machine.trim().is_trim()


def test_09_trim_automaton_has_only_useful_states():
    for machine in random_automata():
        if machine.is_trim() and machine.useful_states():
            assert machine.useful_states() == frozenset(machine.states)


def test_09_epsilon_nfa():
    assert not eps().is_trim()
    assert eps().trim().is_trim()


def test_09_gnfa():
    assert not gn().is_trim()
    assert gn().trim().is_trim()


def test_09_gnfa_only_initial_and_final():
    assert gnfa({}).is_trim()


def test_09_gnfa_direct_edge():
    assert gnfa({("i", "f"): "a"}).is_trim()


# ---------------------------------------------------------------------------
# 10. Composantes fortement connexes
# ---------------------------------------------------------------------------

def test_10_line_all_singletons():
    assert line().strongly_connected_components() == {
        frozenset({"0"}), frozenset({"1"}), frozenset({"2"})
    }


def test_10_single_cycle():
    assert even().strongly_connected_components() == {frozenset({"0", "1"})}


def test_10_two_cycles():
    assert twin().strongly_connected_components() == {
        frozenset({"0", "1"}), frozenset({"2", "3"})
    }


def test_10_single_state():
    assert single().strongly_connected_components() == {frozenset({"0"})}


def test_10_self_loop():
    assert loop().strongly_connected_components() == {frozenset({"0"})}


def test_10_diamond_is_acyclic():
    assert len(diamond().strongly_connected_components()) == 4


def test_10_epsilon_cycle():
    assert eps().strongly_connected_components() == {
        frozenset({"0", "1"}), frozenset({"2"}), frozenset({"3"})
    }


def test_10_includes_inaccessible_states():
    assert frozenset({"x"}) in messy().strongly_connected_components()


def test_10_nondeterministic():
    assert nondet().strongly_connected_components() == {
        frozenset({"0"}), frozenset({"1"})
    }


def test_10_gnfa():
    assert gn().strongly_connected_components() == {
        frozenset({"i"}), frozenset({"m"}),
        frozenset({"f"}), frozenset({"d"}),
    }


def test_10_returns_frozenset_of_frozensets():
    result = twin().strongly_connected_components()
    assert isinstance(result, frozenset)
    assert all(isinstance(c, frozenset) for c in result)


def test_10_partition_of_states():
    for machine in random_automata():
        components = machine.strongly_connected_components()
        union = set().union(*components)
        assert union == set(machine.states)
        assert sum(len(c) for c in components) == len(machine.states)


def test_10_matches_mutual_reachability():
    for machine in random_automata():
        reach = closure_reference(machine)
        components = machine.strongly_connected_components()
        for p in machine.states:
            for q in machine.states:
                same = any(p in c and q in c for c in components)
                assert same == (reach[(p, q)] and reach[(q, p)])


def test_10_cycle_of_one_hundred_states():
    size = 100
    ring = dfa({str(i): {"a": str((i + 1) % size)} for i in range(size)},
               {"0"})
    assert ring.strongly_connected_components() == {
        frozenset(str(i) for i in range(size))
    }


def test_10_long_chain_without_recursion_error():
    size = 5000
    chain = dfa(
        {str(i): ({"a": str(i + 1)} if i < size - 1 else {})
         for i in range(size)},
        {str(size - 1)},
    )
    assert len(chain.strongly_connected_components()) == size


def test_10_does_not_modify_automaton():
    machine = twin()
    machine.strongly_connected_components()
    assert machine.states == {"0", "1", "2", "3"}
