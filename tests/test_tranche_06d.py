"""Tranche 6d : morphismes d'automates (n°61) et monoïde syntaxique (n°62).

Références indépendantes : membership par simulation (``reference_accepts``),
partition des états par comparaison brute de leurs langages, équivalence
syntaxique par contextes (x, y) énumérés, axiomes de monoïde sur la table
de Cayley.
"""

import dataclasses
import itertools
import random

import pytest

from automata_extensions.fa import ExtendedDFA, ExtendedNFA
from automata_extensions.monoide import SyntacticMonoid, TransitionMonoid

from automata_samples import (
    all_words,
    dfa,
    diamond,
    eps,
    even,
    gn,
    line,
    loop,
    messy,
    nfa,
    nondet,
    random_automata,
    ref_lang,
    reference_accepts,
    run_from,
    single,
    single_final,
    twin,
)

WORDS5 = list(all_words(5))
WORDS3 = list(all_words(3))


def complete_dfas(count=40, seed=7):
    """DFA complets aléatoires de 1 à 4 états sur {a, b}."""
    rng = random.Random(seed)
    result = []
    for _ in range(count):
        n = rng.randint(1, 4)
        states = [str(i) for i in range(n)]
        table = {q: {s: rng.choice(states) for s in "ab"} for q in states}
        finals = {q for q in states if rng.random() < 0.4}
        result.append(dfa(table, finals))
    return result


COMPLETE = complete_dfas()


def signature(monoid):
    """Données comparables de deux monoïdes (indépendantes des états)."""
    return (
        monoid.representatives,
        monoid.accepting(),
        dict(monoid.cayley_table()),
    )


def language_set(automaton, length):
    return ref_lang(automaton, length)


def equivalent_states(machine):
    """Partition d'un DFA complet par comparaison brute des langages."""
    classes = {}
    for q in machine.states:
        key = frozenset(w for w in WORDS5 if run_from(machine, q, w))
        classes.setdefault(key, set()).add(q)
    return [frozenset(c) for c in classes.values()]


# ---------------------------------------------------------------------------
# n°62 : monoïde de transition et monoïde syntaxique
# ---------------------------------------------------------------------------


def test_mixin_attached_to_every_automaton_type():
    for machine in (line(), nondet(), gn()):
        assert isinstance(machine.transition_monoid(), TransitionMonoid)
        assert isinstance(machine.syntactic_monoid(), SyntacticMonoid)
    assert issubclass(SyntacticMonoid, TransitionMonoid)


def test_identity_is_empty_word_and_first():
    for machine in COMPLETE:
        monoid = machine.transition_monoid()
        assert monoid.identity == "" == monoid.representatives[0]
        assert monoid.element("") == ""
        assert len(monoid) == len(monoid.representatives) >= 1


def test_line_transition_monoid_by_hand():
    # 0 -a-> 1 -b-> 2 : éléments ε, a, b, ab et le zéro aa (= ba = bb)
    monoid = line().transition_monoid()
    assert monoid.representatives == ("", "a", "b", "aa", "ab")
    assert monoid.zero() == "aa"
    assert monoid.element("ba") == monoid.element("bb") == "aa"
    assert monoid.element("aba") == "aa"
    assert monoid.multiply("a", "b") == "ab"
    assert monoid.multiply("b", "a") == "aa"
    assert not monoid.is_commutative()
    assert monoid.idempotents() == {"", "aa"}
    assert monoid.accepting() == {"ab"}


def test_even_syntactic_monoid_by_hand():
    # (aa)* : a est son propre inverse, b est le zéro
    monoid = even().syntactic_monoid()
    assert monoid.representatives == ("", "a", "b")
    assert monoid.multiply("a", "a") == ""
    assert monoid.multiply("a", "b") == monoid.multiply("b", "a") == "b"
    assert monoid.zero() == "b"
    assert monoid.idempotents() == {"", "b"}
    assert monoid.is_commutative()
    assert not monoid.is_group()
    assert not monoid.is_aperiodic()
    assert monoid.accepting() == {""}


def test_loop_identifies_a_with_empty_word():
    monoid = loop().syntactic_monoid()
    assert monoid.representatives == ("", "b")
    assert monoid.element("aaa") == ""
    assert monoid.element("aba") == "b"
    assert monoid.is_aperiodic() and monoid.is_commutative()
    assert not monoid.is_group()


def test_z2_is_a_group_and_not_aperiodic():
    parity = dfa({"0": {"a": "1"}, "1": {"a": "0"}}, {"0"}, symbols="a")
    monoid = parity.syntactic_monoid()
    assert monoid.representatives == ("", "a")
    assert monoid.is_group() and monoid.is_commutative()
    assert not monoid.is_aperiodic()
    assert monoid.zero() is None
    assert monoid.idempotents() == {""}


def test_trivial_languages():
    empty = single().syntactic_monoid()
    assert len(empty) == 1 and empty.accepting() == frozenset()
    assert empty.is_group() and empty.is_aperiodic() and empty.zero() == ""
    only_epsilon = single_final().syntactic_monoid()
    assert only_epsilon.representatives == ("", "a")
    assert only_epsilon.accepting() == {""}
    assert only_epsilon.zero() == "a"
    assert only_epsilon.element("b") == "a"


def test_transition_monoid_counts_inaccessible_states():
    # messy : langage {a}, mais "x" (inaccessible) et "p" comptent
    transition = messy().transition_monoid()
    syntactic = messy().syntactic_monoid()
    assert len(transition) == 5
    images = {"0": "1", "1": "puits", "p": "p", "x": "1", "puits": "puits"}
    assert transition.transformation("a") == tuple(
        images[q] for q in transition.states
    )
    assert syntactic.representatives == ("", "a", "b")
    assert syntactic.element("aa") == syntactic.element("ba") == "b"


def test_recognizes_matches_reference_for_every_kind_of_automaton():
    machines = COMPLETE + random_automata(30) + [eps(), nondet(), messy()]
    for machine in machines:
        monoid = machine.syntactic_monoid()
        expected = ref_lang(machine, 5)
        assert {w for w in WORDS5 if monoid.recognizes(w)} == expected
        assert {w for w in WORDS5 if monoid.element(w) in monoid.accepting()
                } == expected


def test_gnfa_monoid_equals_dfa_monoid():
    ab_star = dfa({"0": {"a": "1"}, "1": {"b": "1"}, "1x": {}}, {"1"})
    assert signature(gn().syntactic_monoid()) == signature(
        ab_star.syntactic_monoid()
    )


def test_syntactic_monoid_ignores_representation():
    for machine in COMPLETE + random_automata(24):
        reference = signature(machine.syntactic_monoid())
        assert signature(machine.minimize().syntactic_monoid()) == reference
        assert signature(machine.nfa_to_dfa().syntactic_monoid()) == reference
        assert signature(machine.determinize().syntactic_monoid()) == reference


def test_syntactic_congruence_matches_context_definition():
    # u ≡ v  <=>  pour tous x, y : xuy ∈ L ⇔ xvy ∈ L  (contextes ≤ 3
    # suffisent pour un DFA minimal de ≤ 4 états)
    short = list(all_words(2))
    for machine in COMPLETE:
        language = ref_lang(machine, 8)
        monoid = machine.syntactic_monoid()
        for u, v in itertools.combinations(short, 2):
            same = all(
                ((x + u + y) in language) == ((x + v + y) in language)
                for x in WORDS3 for y in WORDS3
            )
            assert (monoid.element(u) == monoid.element(v)) == same


def test_transition_monoid_is_a_monoid_and_homomorphism():
    for machine in COMPLETE[:25] + random_automata(10):
        monoid = machine.transition_monoid()
        reps = monoid.representatives
        table = monoid.cayley_table()
        assert set(table.values()) <= set(reps)
        for u, v in itertools.product(reps, repeat=2):
            assert table[(u, v)] == monoid.multiply(u, v)
            assert table[(u, v)] == monoid.element(u + v)
        for u in reps:
            assert table[("", u)] == u == table[(u, "")]
        for u, v, w in itertools.product(reps[:6], repeat=3):
            assert table[(table[(u, v)], w)] == table[(u, table[(v, w)])]


def test_transformation_matches_direct_simulation():
    for machine in COMPLETE[:20]:
        full = machine.complete()
        monoid = machine.transition_monoid()
        for word in WORDS3:
            expected = []
            for q in monoid.states:
                current = q
                for letter in word:
                    current = full.transitions[current][letter]
                expected.append(current)
            assert monoid.transformation(word) == tuple(expected)


def test_aperiodic_and_group_follow_their_definitions():
    for machine in COMPLETE:
        monoid = machine.syntactic_monoid()
        table, reps, n = monoid.cayley_table(), monoid.representatives, len(
            monoid)

        def power(x, k):
            result = ""
            for _ in range(k):
                result = table[(result, x)]
            return result

        assert monoid.is_aperiodic() == all(
            power(x, n) == power(x, n + 1) for x in reps
        )
        assert monoid.is_group() == all(
            any(table[(x, y)] == "" == table[(y, x)] for y in reps)
            for x in reps
        )
        assert monoid.is_commutative() == all(
            table[(x, y)] == table[(y, x)] for x in reps for y in reps
        )
        zeros = [z for z in reps
                 if all(table[(z, x)] == z == table[(x, z)] for x in reps)]
        assert monoid.zero() == (zeros[0] if zeros else None)
        assert monoid.idempotents() == {e for e in reps
                                        if table[(e, e)] == e}


def test_syntactic_monoid_is_a_quotient_of_the_transition_monoid():
    for machine in COMPLETE:
        transition = machine.transition_monoid()
        syntactic = machine.syntactic_monoid()
        assert len(syntactic) <= len(transition)
        for u, v in itertools.combinations(WORDS3, 2):
            if transition.element(u) == transition.element(v):
                assert syntactic.element(u) == syntactic.element(v)


def test_syntactic_class_is_element():
    monoid = twin().syntactic_monoid()
    for word in WORDS5:
        assert monoid.syntactic_class(word) == monoid.element(word)
    assert "" in monoid and "zzz" not in monoid
    assert list(monoid) == list(monoid.representatives)


def test_foreign_symbol_is_rejected():
    monoid = line().syntactic_monoid()
    for call in (monoid.element, monoid.transformation, monoid.recognizes):
        with pytest.raises(ValueError):
            call("ac")
    with pytest.raises(ValueError):
        monoid.multiply("a", "c")
    with pytest.raises(ValueError):
        monoid.multiply("c", "a")


def test_monoid_is_immutable_and_automaton_untouched():
    machine = twin()
    before = (set(machine.states), dict(machine.transitions))
    monoid = machine.syntactic_monoid()
    assert (set(machine.states), dict(machine.transitions)) == before
    with pytest.raises(dataclasses.FrozenInstanceError):
        monoid.initial = 1
    with pytest.raises(TypeError):
        monoid.cayley_table()[("", "")] = "a"


def test_representatives_are_shortest_then_alphabetical():
    for machine in COMPLETE:
        monoid = machine.transition_monoid()
        for rep in monoid.representatives:
            smaller = [w for w in WORDS5
                       if (len(w), w) < (len(rep), rep)]
            assert all(monoid.element(w) != rep for w in smaller)
            assert monoid.element(rep) == rep


# ---------------------------------------------------------------------------
# n°61 : morphismes, fusion, projection
# ---------------------------------------------------------------------------


def test_identity_is_a_strict_morphism():
    for machine in COMPLETE + random_automata(20) + [eps(), messy()]:
        identity = {q: q for q in machine.states}
        assert machine.is_morphism(machine, identity)
        assert machine.find_morphism(machine) is not None


def test_is_morphism_rejections():
    parity = even()
    target = loop()
    both = {"0": "0", "1": "0"}
    assert parity.is_morphism(target, both, strict=False)
    assert not parity.is_morphism(target, both)  # 1 non final -> final
    assert not parity.is_morphism(target, {"0": "0"}, strict=False)
    assert not parity.is_morphism(target, {"0": "0", "1": "9"}, strict=False)
    # état initial mal envoyé
    other = dfa({"s": {"a": "t"}, "t": {"a": "s"}}, {"s"}, initial="s")
    assert not parity.is_morphism(other, {"0": "t", "1": "s"})
    assert parity.is_morphism(other, {"0": "s", "1": "t"})
    # transition non préservée
    assert not line().is_morphism(loop(), {"0": "0", "1": "0", "2": "0"},
                                  strict=False)
    # final envoyé sur un non-final
    flipped = dfa({"0": {"a": "1"}, "1": {"a": "0"}}, {"1"})
    assert not parity.is_morphism(flipped, {"0": "0", "1": "1"})
    assert not parity.is_morphism(flipped, {"0": "0", "1": "1"}, strict=False)


def test_quotient_by_nerode_classes_is_minimal_and_equivalent():
    for machine in COMPLETE:
        partition = equivalent_states(machine)
        quotient, canonical = machine.quotient(partition)
        assert isinstance(quotient, ExtendedDFA)
        assert len(quotient.states) == len(partition)
        assert len(partition) == len(machine.minimize().states) or (
            machine.accessible_states() != set(machine.states)
        )
        assert ref_lang(quotient, 5) == ref_lang(machine, 5)
        assert machine.is_morphism(quotient, canonical)
        assert set(canonical) == set(machine.states)
        for q, block in canonical.items():
            assert q in block


def test_quotient_is_canonical_morphism_and_unique():
    for machine in COMPLETE:
        accessible = machine.accessible_states() == set(machine.states)
        partition = equivalent_states(machine)
        quotient, canonical = machine.quotient(partition)
        found = machine.find_morphism(quotient)
        assert found is not None
        assert machine.is_morphism(quotient, found)
        if accessible:
            assert found == canonical


def test_quotient_result_for_nfa_grows_language_only():
    rng = random.Random(3)
    for machine in random_automata(40):
        states = sorted(machine.states)
        blocks = {}
        for q in states:
            blocks.setdefault(rng.randint(0, 2), set()).add(q)
        quotient, canonical = machine.quotient(
            blocks.values(), strict=False
        ) if isinstance(machine, ExtendedNFA) else (None, None)
        if quotient is None:
            continue
        assert isinstance(quotient, ExtendedNFA)
        assert ref_lang(machine, 5) <= ref_lang(quotient, 5)
        assert machine.is_morphism(quotient, canonical, strict=False)


def test_quotient_validations():
    machine = twin()
    states = sorted(machine.states)
    with pytest.raises(ValueError):  # état manquant
        machine.quotient([{"0", "1"}, {"2"}])
    with pytest.raises(ValueError):  # état dans deux blocs
        machine.quotient([{"0", "1"}, {"1", "2"}, {"3"}])
    with pytest.raises(ValueError):  # état inconnu
        machine.quotient([{q} for q in states] + [{"zz"}])
    with pytest.raises(ValueError):  # bloc vide
        machine.quotient([{q} for q in states] + [set()])
    with pytest.raises(ValueError):  # bloc mixte, strict
        machine.quotient([{"0", "3"}, {"1"}, {"2"}])
    with pytest.raises(ValueError):  # non compatible avec les transitions
        machine.quotient([{"0", "2"}, {"1"}, {"3"}], strict=False)


def test_quotient_non_strict_and_names():
    merged, canonical = twin().quotient(
        [{"0", "1"}, {"2", "3"}], strict=False
    )
    left, right = frozenset({"0", "1"}), frozenset({"2", "3"})
    assert merged.states == {left, right}
    assert merged.initial_state == left
    assert merged.final_states == {right}
    assert merged.transitions[left] == {"a": left, "b": right}
    assert merged.transitions[right] == {"a": right}
    assert canonical == {"0": left, "1": left, "2": right, "3": right}


def test_quotient_rename_numbers_blocks_in_state_order():
    quotient, canonical = twin().quotient(
        [{"2", "3"}, {"0", "1"}], strict=False, rename=True
    )
    assert canonical == {"0": 0, "1": 0, "2": 1, "3": 1}
    assert quotient.states == {0, 1}
    assert quotient.initial_state == 0 and quotient.final_states == {1}


def test_quotient_of_partial_dfa_stays_partial():
    quotient, canonical = diamond().quotient(
        [{"0"}, {"1", "2"}, {"3"}]
    )
    middle = canonical["1"]
    assert quotient.transitions[canonical["0"]] == {
        "a": middle, "b": middle
    }
    assert ref_lang(quotient, 4) == {"aa", "ba"}


def test_quotient_nfa_drops_epsilon_self_loops():
    quotient, canonical = eps().quotient(
        [{"0", "1"}, {"2"}, {"3"}], strict=True
    )
    block = canonical["0"]
    assert "" not in quotient.transitions[block]
    assert ref_lang(quotient, 4) == {"a"}


def test_merge_states_matches_naive_congruence_closure():
    def naive(machine, group):
        blocks = [set(group)] + [{q} for q in machine.states - set(group)]
        changed = True
        while changed:
            changed = False
            for a in "ab":
                for block in blocks:
                    targets = {machine.transitions[q][a]
                               for q in block if a in machine.transitions[q]}
                    owners = [b for b in blocks if b & targets]
                    if len(owners) > 1:
                        merged = set().union(*owners)
                        blocks = [b for b in blocks if b not in owners]
                        blocks.append(merged)
                        changed = True
                        break
                if changed:
                    break
        return {frozenset(b) for b in blocks}

    rng = random.Random(11)
    for machine in COMPLETE:
        states = sorted(machine.states)
        group = set(rng.sample(states, rng.randint(1, len(states))))
        quotient, canonical = machine.merge_states(group)
        assert set(canonical.values()) == naive(machine, group)
        assert len({canonical[q] for q in group}) == 1


def test_merge_states_by_hand():
    merged, canonical = even().merge_states({"0", "1"})
    assert len(merged.states) == 1
    assert ref_lang(merged, 4) == {"", "a", "aa", "aaa", "aaaa"}
    closed, canonical = twin().merge_states({"0", "2"})
    assert canonical["0"] == canonical["2"]
    assert canonical["1"] == canonical["3"]
    assert len(closed.states) == 2


def test_merge_states_options_and_errors():
    machine = twin()
    with pytest.raises(ValueError):
        machine.merge_states({"0", "2"}, close=False)
    quotient, _ = machine.merge_states({"0", "1"}, close=False)
    assert len(quotient.states) == 3
    with pytest.raises(ValueError):
        machine.merge_states({"0", "3"}, strict=True)
    with pytest.raises(ValueError):
        machine.merge_states([])
    with pytest.raises(ValueError):
        machine.merge_states({"0", "zz"})
    alone, canonical = machine.merge_states({"1"})
    assert len(alone.states) == len(machine.states)
    assert ref_lang(alone, 5) == ref_lang(machine, 5)


def test_merging_equivalent_states_keeps_language():
    checked = 0
    for machine in COMPLETE:
        for block in equivalent_states(machine):
            if len(block) > 1:
                quotient, _ = machine.merge_states(block, strict=True)
                assert ref_lang(quotient, 5) == ref_lang(machine, 5)
                checked += 1
    assert checked >= 3


def test_projection_onto_a_component_is_a_morphism():
    cycle3 = dfa(
        {"0": {"a": "1"}, "1": {"a": "2"}, "2": {"a": "0"}}, {"0"}
    )
    product = even().intersection(cycle3)
    assert len(product.states) == 6
    first = {s: s[0] for s in product.states}
    second = {s: s[1] for s in product.states}
    assert product.is_morphism(even(), first, strict=False)
    assert product.is_morphism(cycle3, second, strict=False)
    assert not product.is_morphism(even(), first)  # strict : faux
    assert not product.is_morphism(cycle3, first, strict=False)
    assert not product.is_morphism(even(), second, strict=False)


def test_find_morphism_none_when_languages_incompatible():
    assert line().find_morphism(loop()) is None
    assert loop().find_morphism(line()) is None
    assert even().find_morphism(loop()) is None  # strict
    found = even().find_morphism(loop(), strict=False)
    assert found == {"0": "0", "1": "0"}


def test_find_morphism_for_nfa_and_unreachable_states():
    found = messy().find_morphism(messy().minimize(), strict=False)
    assert found is not None
    assert messy().is_morphism(messy().minimize(), found, strict=False)
    found = nondet().find_morphism(nondet())
    assert nondet().is_morphism(nondet(), found)
    # 3 états de départ envoyés sur 1 seul état final bouclant
    assert diamond().find_morphism(
        dfa({"0": {"a": "0", "b": "0"}}, {"0"}), strict=False
    ) == {q: "0" for q in diamond().states}


def test_homomorphic_image_non_erasing_matches_definition():
    mappings = [
        {"a": "b", "b": "a"},
        {"a": "bb", "b": "a"},
        {"a": "ab", "b": "b"},
        {"a": "aba", "b": "bb"},
    ]
    for machine in COMPLETE[:20] + random_automata(20):
        for h in mappings:
            image = machine.homomorphic_image(h)
            assert isinstance(image, ExtendedNFA)
            expected = {
                "".join(h[c] for c in w) for w in ref_lang(machine, 5)
            }
            expected = {w for w in expected if len(w) <= 5}
            assert ref_lang(image, 5) == expected


def test_projection_matches_definition():
    rng_machines = COMPLETE[:25]
    for machine in rng_machines:
        for keep in ("a", "b"):
            result = machine.project(keep)
            assert result.input_symbols == {keep}
            source = ref_lang(machine, 9)
            image = {w.replace("b" if keep == "a" else "a", "")
                     for w in source}
            short = {w for w in image if len(w) <= 3}
            computed = {keep * k for k in range(4)
                        if reference_accepts(result, keep * k)}
            assert computed == short


def test_projection_on_full_or_empty_alphabet():
    for machine in COMPLETE[:15]:
        full = machine.project("ab")
        assert ref_lang(full, 5) == ref_lang(machine, 5)
        nothing = machine.project("")
        assert nothing.input_symbols == set()
        assert reference_accepts(nothing, "") == bool(ref_lang(machine, 8))
    assert line().project("a").input_symbols == {"a"}
    assert reference_accepts(line().project("a"), "a")
    assert not reference_accepts(line().project("a"), "")
    assert not reference_accepts(line().project("a"), "aa")


def test_homomorphic_image_structure_and_fresh_states():
    machine = nfa(
        {("hom", 0): {"a": {1}}, 1: {}}, {("hom", 0), 1}, {1},
        initial=("hom", 0),
    )
    image = machine.homomorphic_image({"a": "aa", "b": ""})
    assert len(image.states) == 3
    assert {("hom", 0), 1} < image.states
    assert reference_accepts(image, "aa")
    assert not reference_accepts(image, "a")
    assert not reference_accepts(image, "aaa")
    # un seul état intermédiaire par lettre en trop
    long = line().homomorphic_image({"a": "abab", "b": "b"})
    assert len(long.states) == 3 + 3
    assert ref_lang(long, 6) == {"ababb"}


def test_homomorphic_image_keeps_epsilon_edges_and_alphabet():
    image = eps().homomorphic_image({"a": "b", "b": "a"})
    assert ref_lang(image, 4) == {"b"}
    assert image.input_symbols == {"a", "b"}
    widened = eps().homomorphic_image({"a": "b", "b": "a"},
                                      alphabet="abc")
    assert widened.input_symbols == {"a", "b", "c"}


def test_homomorphic_image_validations():
    with pytest.raises(ValueError):
        line().homomorphic_image({"a": "a"})  # b sans image
    with pytest.raises(ValueError):
        line().homomorphic_image({"a": "a", "b": 3})
    with pytest.raises(ValueError):
        line().homomorphic_image({"a": "a", "b": "c"}, alphabet="ab")
    with pytest.raises(ValueError):
        line().project("c")


def test_gnfa_is_rejected_by_state_level_operations():
    machine = gn()
    with pytest.raises(TypeError):
        machine.quotient([machine.states])
    with pytest.raises(TypeError):
        machine.merge_states(machine.states)
    with pytest.raises(TypeError):
        machine.is_morphism(machine, {})
    with pytest.raises(TypeError):
        machine.find_morphism(machine)
    with pytest.raises(TypeError):
        machine.homomorphic_image({"a": "a", "b": "b"})
    with pytest.raises(TypeError):
        machine.project("a")
    # via determinize, tout redevient possible
    assert machine.determinize().project("a") is not None


def test_operations_do_not_modify_their_operand():
    machine = twin()
    snapshot = (set(machine.states), {q: dict(r) for q, r
                                      in machine.transitions.items()})
    machine.quotient([{"0", "1"}, {"2", "3"}], strict=False)
    machine.merge_states({"0", "2"})
    machine.homomorphic_image({"a": "aa", "b": "b"})
    machine.project("a")
    machine.find_morphism(machine)
    assert snapshot == (set(machine.states), {
        q: dict(r) for q, r in machine.transitions.items()})


# ---------------------------------------------------------------------------
# Cas ajoutés après l'analyse des mutants survivants
# ---------------------------------------------------------------------------


def left_zero_band():
    """Monoïde {1, a, b} avec ab = a et ba = b (a et b : zéros à gauche)."""
    return dfa(
        {
            "0": {"a": "0", "b": "0"},
            "1": {"a": "1", "b": "1"},
            "2": {"a": "0", "b": "1"},
        },
        {"0"},
        initial="2",
        symbols="ab",
    )


def test_left_zero_is_not_a_zero_and_noncommutative():
    monoid = left_zero_band().syntactic_monoid()
    assert monoid.representatives == ("", "a", "b")
    assert monoid.multiply("a", "b") == "a"
    assert monoid.multiply("b", "a") == "b"
    assert monoid.zero() is None
    assert not monoid.is_commutative()
    assert not monoid.is_group()
    assert monoid.idempotents() == {"a", "b", ""}
    assert monoid.is_aperiodic()


def test_states_are_sorted_and_initial_may_be_anywhere():
    machine = dfa({"0": {"a": "1"}, "1": {"a": "1"}}, {"1"}, initial="1")
    monoid = machine.syntactic_monoid()
    assert monoid.recognizes("") and monoid.recognizes("aaa")
    assert not monoid.recognizes("b")
    assert monoid.accepting() == {""}
    transition = machine.transition_monoid()
    assert transition.recognizes("") and transition.recognizes("aaa")
    assert not transition.recognizes("b")
    assert transition.accepting() == {"", "a"}
    assert transition.states == ("0", "1", "puits")
    assert transition.initial == 1
    assert line().transition_monoid().states == ("0", "1", "2", "puits")


def test_is_morphism_checks_isolated_states_and_initial_alone():
    isolated = dfa({"0": {}, "z": {}}, set())
    lonely = dfa({"s": {}, "t": {}}, set(), initial="s")
    assert isolated.is_morphism(lonely, {"0": "s", "z": "t"})
    assert not isolated.is_morphism(lonely, {"0": "s", "z": "nowhere"})
    star = loop()
    shifted = dfa({"s": {"a": "t"}, "t": {"a": "t"}}, {"t"}, initial="s")
    assert not star.is_morphism(shifted, {"0": "t"})
    assert star.find_morphism(shifted, strict=False) is None


def test_find_morphism_takes_first_candidate_in_repr_order():
    isolated = dfa({"0": {}, "z": {}}, set())
    lonely = dfa({"s": {}, "t": {}}, set(), initial="s")
    assert isolated.find_morphism(lonely) == {"0": "s", "z": "s"}


def test_quotient_rejects_state_listed_in_two_blocks():
    with pytest.raises(ValueError):
        twin().quotient(
            [{"0", "1"}, {"1"}, {"2"}, {"3"}], strict=False
        )


def test_merge_states_on_nfa_does_not_propagate():
    machine = nondet()
    merged, canonical = machine.merge_states({"0"})
    assert len(merged.states) == 2
    assert canonical["0"] != canonical["1"]


def test_homomorphic_image_ignores_unrelated_keys():
    image = eps().homomorphic_image({"a": "a", "b": "b", "": "zz"})
    assert ref_lang(image, 4) == {"a"}
    assert image.input_symbols == {"a", "b"}


def test_noncommuting_pair_found_away_from_first_elements():
    # a : zéro (tout va au puits P) ; b, c : zéros à gauche sur {0, 1}
    machine = dfa(
        {
            "0": {"a": "P", "b": "0", "c": "0"},
            "1": {"a": "P", "b": "1", "c": "1"},
            "2": {"a": "P", "b": "0", "c": "1"},
            "P": {"a": "P", "b": "P", "c": "P"},
        },
        {"0"},
        initial="2",
        symbols="abc",
    )
    monoid = machine.syntactic_monoid()
    assert monoid.representatives == ("", "a", "b", "c")
    assert monoid.zero() == "a"
    assert monoid.multiply("b", "c") == "b"
    assert monoid.multiply("c", "b") == "c"
    assert not monoid.is_commutative()
