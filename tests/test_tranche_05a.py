"""Tranche 5a : algorithmes n°42 à 44 (union, intersection, différence)."""

import copy
import itertools

import pytest

from automata_samples import (
    dfa, diamond, eps, even, gn, gnfa, line, loop, messy, nondet,
    random_automata, ref_lang, reference_accepts, single, single_final,
    twin,
)
from automata_extensions.fa import ExtendedDFA, ExtendedNFA

SAMPLES = [line, loop, single, single_final, messy, even, twin, diamond,
           eps, nondet, gn]
NAMES = [make.__name__ for make in SAMPLES]
LANG = {make.__name__: ref_lang(make(), 6) for make in SAMPLES}
PAIRS = [
    (even, nondet), (nondet, even), (line, diamond), (twin, even),
    (eps, nondet), (gn, even), (single, line), (single_final, line),
    (loop, twin), (messy, even), (line, line), (gn, gn), (diamond, twin),
    (nondet, eps), (even, even), (single, single),
]
PAIR_IDS = [f"{a.__name__}-{b.__name__}" for a, b in PAIRS]


def snapshot(machine):
    """Copie comparable de l'automate pour vérifier l'immuabilité."""
    return (
        set(machine.states),
        repr(sorted(machine._edges(), key=repr)),
        machine.initial_state,
        set(machine._finals()),
        set(machine.input_symbols),
    )


def words(alphabet, length):
    for size in range(length + 1):
        for letters in itertools.product(alphabet, repeat=size):
            yield "".join(letters)


def lang(machine, alphabet="ab", length=6):
    """Langage borné d'un DFA/NFA par simulation indépendante."""
    return frozenset(
        w for w in words(alphabet, length) if reference_accepts(machine, w)
    )






def only_a():
    """DFA sur {a} : mots de longueur paire."""
    return dfa({"0": {"a": "1"}, "1": {"a": "0"}}, {"0"}, symbols="a")


def only_b():
    """DFA sur {b} : le mot b seul."""
    return dfa({"0": {"b": "1"}, "1": {}}, {"1"}, symbols="b")


def abc_dfa():
    """DFA sur {a,b,c} : mots finissant par c."""
    return dfa(
        {"0": {"a": "0", "b": "0", "c": "1"},
         "1": {"a": "0", "b": "0", "c": "1"}},
        {"1"}, symbols="abc",
    )


def random_pairs(count=80, seed=2026):
    machines = random_automata(count + 1, seed)
    return list(zip(machines, machines[1:]))


# ---------------------------------------------------------------------------
# 42. union
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("first, second", PAIRS, ids=PAIR_IDS)
def test_42_language_is_the_union(first, second):
    result = first().union(second())
    expected = LANG[first.__name__] | LANG[second.__name__]
    assert lang(result) == expected


def test_42_two_dfas_give_a_complete_dfa():
    result = even().union(twin())
    assert isinstance(result, ExtendedDFA) and result.is_complete()


def test_42_mixed_operands_give_an_nfa():
    assert isinstance(even().union(nondet()), ExtendedNFA)
    assert isinstance(nondet().union(even()), ExtendedNFA)


def test_42_nfa_has_a_fresh_initial_state_with_two_epsilons():
    result = nondet().union(eps())
    assert result.initial_state == "start"
    assert result.transitions["start"][""] == {(0, "0"), (1, "0")}


def test_42_nfa_states_are_tagged():
    first, second = nondet(), eps()
    result = first.union(second)
    assert len(result.states) == len(first.states) + len(second.states) + 1
    assert {(0, q) for q in first.states} <= result.states
    assert {(1, q) for q in second.states} <= result.states


def test_42_nfa_final_states_are_the_union_of_the_finals():
    result = nondet().union(eps())
    assert result.final_states == {(0, "1"), (1, "2")}




def test_42_is_commutative_on_languages():
    for first, second in PAIRS:
        assert lang(first().union(second())) == \
            lang(second().union(first()))


def test_42_empty_language_is_neutral():
    for make in (line, even, nondet, eps):
        assert lang(make().union(single())) == LANG[make.__name__]
        assert lang(single().union(make())) == LANG[make.__name__]


def test_42_epsilon_language_adds_the_empty_word():
    result = line().union(single_final())
    assert lang(result) == {"", "ab"}


def test_42_alphabet_is_the_union_of_alphabets():
    result = only_a().union(only_b())
    assert result.input_symbols == {"a", "b"}
    result = even().union(abc_dfa())
    assert result.input_symbols == {"a", "b", "c"}


def test_42_different_alphabets_dfa():
    result = only_a().union(abc_dfa())
    expected = {w for w in words("abc", 5)
                if (set(w) <= {"a"} and len(w) % 2 == 0)
                or w.endswith("c")}
    assert lang(result, "abc", 5) == expected


def test_42_different_alphabets_nfa():
    result = nondet().union(abc_dfa())
    expected = {w for w in words("abc", 5)
                if (w and set(w) == {"a"}) or w.endswith("c")}
    assert lang(result, "abc", 5) == expected


def test_42_does_not_modify_operands():
    for first, second in PAIRS:
        one, two = first(), second()
        before = snapshot(one), snapshot(two)
        one.union(two)
        assert (snapshot(one), snapshot(two)) == before


def test_42_gnfa_operand():
    result = gn().union(even())
    assert lang(result) == LANG["gn"] | LANG["even"]
    assert isinstance(result, ExtendedNFA)


def test_42_gnfa_with_gnfa():
    other = gnfa({("i", "f"): "b*"})
    result = gn().union(other)
    assert result.accepts("bbb") and result.accepts("abb")
    assert not result.accepts("ba")


def test_42_minify_returns_the_minimal_dfa():
    result = even().union(nondet(), minify=True)
    assert isinstance(result, ExtendedDFA) and result.is_minimal()
    assert result.states == set(range(len(result.states)))
    assert lang(result) == LANG["even"] | LANG["nondet"]


def test_42_minify_on_dfas():
    result = line().union(diamond(), minify=True)
    assert result.is_minimal()
    assert lang(result) == {"ab", "aa", "ba"}


def test_42_pair_states_show_the_dead_component():
    result = line().union(loop())
    assert any(isinstance(q, tuple) and "∅" in map(str, q)
               for q in result.states)


def test_42_dead_component_survives_copy():
    result = line().union(loop())
    clone = copy.deepcopy(result)
    assert clone.states == result.states
    assert clone.final_states == result.final_states


def test_42_product_size_is_bounded():
    for first, second in PAIRS:
        one, two = first(), second()
        if isinstance(one, ExtendedDFA) and isinstance(two, ExtendedDFA):
            result = one.union(two)
            assert len(result.states) <= (len(one.states) + 1) * \
                (len(two.states) + 1)




def test_42_random_pairs():
    for first, second in random_pairs():
        assert lang(first.union(second), "ab", 5) == \
            lang(first, "ab", 5) | lang(second, "ab", 5)


# ---------------------------------------------------------------------------
# 43. intersection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("first, second", PAIRS, ids=PAIR_IDS)
def test_43_language_is_the_intersection(first, second):
    result = first().intersection(second())
    expected = LANG[first.__name__] & LANG[second.__name__]
    assert lang(result) == expected


def test_43_two_dfas_give_a_dfa():
    assert isinstance(even().intersection(twin()), ExtendedDFA)


def test_43_nfa_operand_gives_an_nfa():
    assert isinstance(even().intersection(nondet()), ExtendedNFA)


def test_43_is_the_product():
    for first, second in PAIRS:
        if first is gn or second is gn:
            continue
        one, two = first(), second()
        assert one.intersection(two).states == one.product(two).states


def test_43_final_states_need_both_components():
    result = even().intersection(nondet())
    assert result.final_states <= {(a, b) for a in "01" for b in "01"}
    assert all(p == "0" and q == "1" for p, q in result.final_states)


def test_43_is_commutative_on_languages():
    for first, second in PAIRS:
        assert lang(first().intersection(second())) == \
            lang(second().intersection(first()))




def test_43_with_empty_language_is_empty():
    for make in (line, even, nondet, eps):
        assert lang(make().intersection(single())) == frozenset()
        assert make().intersection(single()).is_empty()


def test_43_with_universal_language_is_neutral():
    universal = dfa({"0": {"a": "0", "b": "0"}}, {"0"})
    for make in (line, even, nondet, eps, twin):
        assert lang(make().intersection(universal)) == LANG[make.__name__]


def test_43_disjoint_languages():
    assert even().intersection(line()).is_empty()


def test_43_alphabet_is_the_union_of_alphabets():
    assert even().intersection(abc_dfa()).input_symbols == {"a", "b", "c"}


def test_43_different_alphabets():
    result = only_a().intersection(abc_dfa())
    assert lang(result, "abc", 5) == frozenset()
    result = only_a().intersection(
        dfa({"0": {"a": "0"}}, {"0"}, symbols="a"))
    assert lang(result, "abc", 5) == {"", "aa", "aaaa"}


def test_43_does_not_modify_operands():
    for first, second in PAIRS:
        one, two = first(), second()
        before = snapshot(one), snapshot(two)
        one.intersection(two)
        assert (snapshot(one), snapshot(two)) == before


def test_43_gnfa_operand():
    result = gn().intersection(nondet())
    assert lang(result) == LANG["gn"] & LANG["nondet"]
    assert result.accepts("a") and not result.accepts("ab")


def test_43_epsilon_transitions_are_handled():
    result = eps().intersection(nondet())
    assert lang(result) == {"a"}


def test_43_minify():
    result = even().intersection(nondet(), minify=True)
    assert isinstance(result, ExtendedDFA) and result.is_minimal()
    assert lang(result) == LANG["even"] & LANG["nondet"]


def test_43_de_morgan_with_difference():
    for first, second in ((even, nondet), (twin, even), (line, diamond)):
        one, two = first(), second()
        inter = lang(one.intersection(two))
        assert inter == lang(one.difference(one.difference(two)))




def test_43_random_pairs():
    for first, second in random_pairs():
        assert lang(first.intersection(second), "ab", 5) == \
            lang(first, "ab", 5) & lang(second, "ab", 5)


# ---------------------------------------------------------------------------
# 44. difference
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("first, second", PAIRS, ids=PAIR_IDS)
def test_44_language_is_the_difference(first, second):
    result = first().difference(second())
    expected = LANG[first.__name__] - LANG[second.__name__]
    assert lang(result) == expected


def test_44_two_dfas_give_a_dfa():
    assert isinstance(even().difference(twin()), ExtendedDFA)


def test_44_nfa_first_operand_gives_an_nfa():
    assert isinstance(nondet().difference(even()), ExtendedNFA)


def test_44_nfa_second_operand_still_gives_a_dfa_for_a_dfa_first():
    assert isinstance(even().difference(nondet()), ExtendedDFA)


def test_44_difference_with_itself_is_empty():
    for make in (line, even, nondet, eps, twin, messy):
        machine = make()
        assert machine.difference(machine).is_empty()


def test_44_difference_with_empty_language_is_neutral():
    for make in (line, even, nondet, eps, twin):
        assert lang(make().difference(single())) == LANG[make.__name__]


def test_44_empty_minus_anything_is_empty():
    for make in (line, even, nondet, eps):
        assert single().difference(make()).is_empty()




def test_44_symbols_unknown_to_the_second_operand_are_kept():
    first = dfa({"0": {"a": "1", "b": "1"}, "1": {}}, {"1"})  # a, b
    second = only_a()
    result = first.difference(second)
    assert lang(result) == {"a", "b"}


def test_44_alphabet_is_the_union_of_alphabets():
    assert only_a().difference(abc_dfa()).input_symbols == {"a", "b", "c"}


def test_44_different_alphabets():
    result = abc_dfa().difference(only_a())
    expected = {w for w in words("abc", 5)
                if w.endswith("c")}
    assert lang(result, "abc", 5) == expected
    result = only_a().difference(abc_dfa())
    assert lang(result, "abc", 5) == {"", "aa", "aaaa"}


def test_44_is_disjoint_from_the_subtrahend():
    for first, second in ((even, nondet), (twin, even), (nondet, diamond)):
        assert first().difference(second()).language_disjoint(second())


def test_44_union_with_intersection_restores_the_first_language():
    for first, second in ((even, nondet), (twin, even), (line, diamond)):
        one, two = first(), second()
        rebuilt = one.difference(two).union(one.intersection(two))
        assert lang(rebuilt) == lang(one)


def test_44_equals_intersection_with_the_complement():
    for first, second in ((even, nondet), (twin, even), (line, diamond)):
        one, two = first(), second()
        via_complement = one.intersection(two.complement())
        assert lang(one.difference(two)) == lang(via_complement)


def test_44_does_not_modify_operands():
    for first, second in PAIRS:
        one, two = first(), second()
        before = snapshot(one), snapshot(two)
        one.difference(two)
        assert (snapshot(one), snapshot(two)) == before


def test_44_gnfa_operands():
    result = gn().difference(nondet())
    assert lang(result) == LANG["gn"] - LANG["nondet"]
    result = even().difference(gn())
    assert lang(result) == LANG["even"] - LANG["gn"]


def test_44_epsilon_transitions_in_both_operands():
    assert lang(eps().difference(nondet())) == frozenset()
    assert lang(nondet().difference(eps())) == LANG["nondet"] - {"a"}


def test_44_minify():
    result = twin().difference(even(), minify=True)
    assert result.is_minimal()
    assert lang(result) == LANG["twin"] - LANG["even"]


def test_44_random_pairs():
    for first, second in random_pairs():
        assert lang(first.difference(second), "ab", 5) == \
            lang(first, "ab", 5) - lang(second, "ab", 5)
