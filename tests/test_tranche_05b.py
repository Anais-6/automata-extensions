"""Tranche 5b : algorithmes n°45 et 46 (concaténation, étoile)."""

import itertools

import pytest

from automata_samples import (
    chain, dfa, diamond, eps, even, gn, gnfa, line, loop, messy, nondet,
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


def concat_lang(first, second, length=6):
    return frozenset(u + v for u in first for v in second
                     if len(u + v) <= length)


def star_lang(language, length=6):
    result, frontier = {""}, {""}
    while frontier:
        new = {u + v for u in frontier for v in language
               if len(u + v) <= length} - result
        result |= new
        frontier = new
    return frozenset(result)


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
# 45. concatenation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("first, second", PAIRS, ids=PAIR_IDS)
def test_45_language_is_the_concatenation(first, second):
    result = first().concatenate(second())
    expected = concat_lang(LANG[first.__name__], LANG[second.__name__])
    assert lang(result) == expected


def test_45_returns_an_nfa():
    for first, second in ((even, twin), (line, nondet), (eps, eps)):
        assert isinstance(first().concatenate(second()), ExtendedNFA)


def test_45_states_are_tagged_without_a_new_state():
    first, second = line(), even()
    result = first.concatenate(second)
    assert result.states == {(0, q) for q in first.states} | \
        {(1, q) for q in second.states}


def test_45_initial_and_final_states():
    first, second = line(), even()
    result = first.concatenate(second)
    assert result.initial_state == (0, "0")
    assert result.final_states == {(1, "0")}


def test_45_one_epsilon_per_final_state_of_the_first():
    first = dfa({"0": {"a": "1", "b": "2"}, "1": {}, "2": {}}, {"1", "2"})
    result = first.concatenate(even())
    epsilons = [e for e in result._edges() if e[1] == ""]
    assert sorted(epsilons) == [((0, "1"), "", (1, "0")),
                                ((0, "2"), "", (1, "0"))]


def test_45_does_not_add_other_epsilons():
    result = line().concatenate(even())
    assert len([e for e in result._edges() if e[1] == ""]) == 1


def test_45_alias_concat():
    assert lang(line().concat(even())) == lang(line().concatenate(even()))


def test_45_empty_language_annihilates():
    for make in (line, even, nondet):
        assert make().concatenate(single()).is_empty()
        assert single().concatenate(make()).is_empty()


def test_45_epsilon_language_is_neutral():
    for make in (line, even, nondet, eps, twin):
        assert lang(make().concatenate(single_final())) == \
            LANG[make.__name__]
        assert lang(single_final().concatenate(make())) == \
            LANG[make.__name__]


def test_45_not_commutative():
    assert lang(line().concatenate(loop())) != \
        lang(loop().concatenate(line()))






def test_45_different_alphabets():
    result = only_a().concatenate(abc_dfa())
    expected = {u + v for u in words("a", 5) if len(u) % 2 == 0
                for v in words("abc", 5)
                if v.endswith("c") and len(u + v) <= 5}
    assert lang(result, "abc", 5) == expected


def test_45_alphabet_is_the_union_of_alphabets():
    assert only_a().concatenate(only_b()).input_symbols == {"a", "b"}


def test_45_does_not_modify_operands():
    for first, second in PAIRS:
        one, two = first(), second()
        before = snapshot(one), snapshot(two)
        one.concatenate(two)
        assert (snapshot(one), snapshot(two)) == before


def test_45_gnfa_operand():
    result = gn().concatenate(line())
    assert result.accepts("aabbab") is False
    assert lang(result) == concat_lang(LANG["gn"], LANG["line"])


def test_45_long_chains():
    result = chain(20).concatenate(chain(20))
    assert result.accepts("a" * 38) and not result.accepts("a" * 37)


def test_45_minify():
    result = line().concatenate(even(), minify=True)
    assert isinstance(result, ExtendedDFA) and result.is_minimal()
    assert lang(result) == concat_lang(LANG["line"], LANG["even"])


def test_45_random_pairs():
    for first, second in random_pairs():
        assert lang(first.concatenate(second), "ab", 5) == concat_lang(
            lang(first, "ab", 5), lang(second, "ab", 5), 5)


def test_45_gnfa_with_a_regex_label():
    machine = gnfa({("i", "f"): "ab*"})
    result = machine.concatenate(line())
    assert result.accepts("abbbab") and result.accepts("aab")
    assert not result.accepts("ab") and not result.accepts("bab")


# ---------------------------------------------------------------------------
# 46. étoile de Kleene
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("make", SAMPLES, ids=NAMES)
def test_46_language_is_the_star(make):
    assert lang(make().star()) == star_lang(LANG[make.__name__])


def test_46_returns_an_nfa():
    for make in (line, even, nondet, eps):
        assert isinstance(make().star(), ExtendedNFA)


def test_46_new_initial_and_final_state():
    result = line().star()
    assert result.initial_state == "start"
    assert result.final_states == {"start"}
    assert result.states == line().states | {"start"}


def test_46_epsilon_edges():
    machine = dfa({"0": {"a": "1", "b": "2"}, "1": {}, "2": {}}, {"1", "2"})
    result = machine.star()
    epsilons = sorted(e for e in result._edges() if e[1] == "")
    assert epsilons == [("1", "", "start"), ("2", "", "start"),
                        ("start", "", "0")]


def test_46_empty_word_is_always_accepted():
    for make in SAMPLES:
        assert make().star().accepts("")


def test_46_star_of_empty_language_is_epsilon():
    assert lang(single().star()) == {""}


def test_46_star_of_epsilon_language_is_epsilon():
    assert lang(single_final().star()) == {""}


def test_46_star_is_idempotent_on_languages():
    for make in (line, even, nondet, eps, twin):
        assert lang(make().star().star()) == lang(make().star())


def test_46_star_of_loop_is_loop():
    assert lang(loop().star()) == LANG["loop"]


def test_46_adding_epsilon_does_not_change_the_star():
    for make in (line, nondet, twin):
        with_eps = make().union(single_final())
        assert lang(with_eps.star()) == lang(make().star())


def test_46_fresh_name_avoids_collision():
    machine = dfa({"start": {"a": "start"}}, {"start"}, initial="start")
    result = machine.star()
    assert result.initial_state == "start'"
    assert len(result.states) == 2


def test_46_double_fresh_name_collision():
    machine = dfa({"start": {"a": "start'"}, "start'": {}}, {"start'"},
                  initial="start")
    result = machine.star()
    assert result.initial_state == "start''"
    assert lang(result, "ab", 4) == {"", "a", "aa", "aaa", "aaaa"}


def test_46_alphabet_is_kept():
    assert even().star().input_symbols == {"a", "b"}
    assert only_a().star().input_symbols == {"a"}


def test_46_alias_kleene_star():
    assert lang(line().kleene_star()) == lang(line().star())


def test_46_does_not_modify():
    for make in SAMPLES:
        machine = make()
        before = snapshot(machine)
        machine.star()
        assert snapshot(machine) == before


def test_46_gnfa():
    result = gn().star()
    assert result.accepts("") and result.accepts("aabb")
    assert lang(result) == star_lang(LANG["gn"])


def test_46_words_must_split_into_words_of_the_language():
    result = line().star()
    assert result.accepts("abab") and not result.accepts("aba")


def test_46_minify():
    result = twin().star(minify=True)
    assert isinstance(result, ExtendedDFA) and result.is_minimal()
    assert lang(result) == star_lang(LANG["twin"])


def test_46_star_of_star_of_union_equals_star_of_concatenation_closure():
    # (a ∪ b)* contient tous les mots sur {a, b}.
    letter = dfa({"0": {"a": "1", "b": "1"}, "1": {}}, {"1"})
    assert lang(letter.star()) == frozenset(words("ab", 6))


def test_46_random_automata():
    for machine in random_automata(80):
        assert lang(machine.star(), "ab", 5) == star_lang(
            lang(machine, "ab", 5), 5)


def test_46_gnfa_with_a_regex_label():
    result = gnfa({("i", "f"): "ab*"}).star()
    assert result.accepts("") and result.accepts("abbaab")
    assert not result.accepts("b") and not result.accepts("ba")
