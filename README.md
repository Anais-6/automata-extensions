# automata-extensions

Extension pédagogique de `automata-lib` **9.2.0** (la bibliothèque d'origine n'est jamais modifiée).
Architecture : héritage multiple + mixins. Les automates sont immuables : chaque algorithme renvoie un nouvel objet.

## Installation

```
pip install automata-lib==9.2.0
pip install -e .[dev]
python -m pytest
```

Graphviz (exécutable `dot`) est nécessaire uniquement pour `svg()`, `pdf()`, `png()`, `animate()` et le dessin des arbres. `dot()`, `tikz()` et `latex()` fonctionnent sans lui.

## Utilisation

```python
from automata_extensions.fa import ExtendedDFA, ExtendedNFA, ExtendedGNFA
from automata_extensions import ContextFreeGrammar, RegularGrammar
from automata_extensions.regex import Regex

dfa = ExtendedDFA(
    states={'1', '2', '3'},
    input_symbols={'a', 'b'},
    transitions={'1': {'a': '2', 'b': '3'}, '2': {'a': '2', 'b': '3'}, '3': {'a': '3', 'b': '3'}},
    initial_state='1',
    final_states={'2'},
)

dfa.accessible_states()
dfa.trim().minimize().to_regex()
dfa.run('aa')
dfa.complement().is_empty()
dfa.counterexample(other)
dfa.tikz()
dfa.svg('automate.svg')
dfa.to_right_grammar()
dfa.syntactic_monoid()

ExtendedDFA.from_derivatives('(a|b)*abb')
ExtendedNFA.from_thompson('(a|b)*abb')
Regex.parse('a(b|c)*').derivative('a')

grammar = ContextFreeGrammar.from_text('S -> aSb | ε')
grammar.parse('aabb').draw('arbre.svg')
```

## Organisation

| Fichier | Contenu |
|---|---|
| `fa/mixins/analyse.py` | DFS/BFS, accessibilité, émondage, composantes fortement connexes, cycles, langage vide/fini, simulation, trace, complétude, déterminisme, ε-fermeture, états distinguables, classes de Myhill–Nerode, minimalité, préfixe-clos |
| `fa/mixins/operations.py` | complétion, complément, produit, union, intersection, différence, concaténation, étoile, quotients, déterminisation, suppression des ε, miroir, minimisation, Brzozowski, fusion d'états, morphismes |
| `fa/mixins/relations.py` | équivalence, inclusion, disjonction, contre-exemple, universalité, isomorphisme |
| `fa/mixins/conversions.py` | NFA, DFA, GNFA, expression régulière par élimination d'états |
| `fa/mixins/algebre.py` | systèmes d'équations, Arden, résiduels, automate résiduel, monoïdes de transition et syntaxique |
| `fa/mixins/grammaire.py` | grammaires linéaires à droite et à gauche |
| `fa/mixins/visualisation.py` | DOT, SVG, PDF, PNG, TikZ, LaTeX, animation HTML |
| `regex/regex.py` | AST, parseur, simplification, nullable, dérivées de Brzozowski, Thompson, DFA par dérivées |
| `grammar.py` | grammaires, dérivations gauche/droite, arbres de dérivation |
| `equations.py` | lemme d'Arden et résolution par élimination de Gauss |
| `monoid.py` | monoïde de transition et monoïde syntaxique |

Toute la logique commune est écrite une seule fois dans `ExtendedFA` ; `ExtendedDFA`, `ExtendedNFA` et `ExtendedGNFA` n'ajoutent que leurs constructeurs (`from_derivatives`, `from_thompson`, `from_regex`).

## Algorithmes et complexités

| Algorithme | Principe | Complexité |
|---|---|---|
| `accessible_states`, `coaccessible_states`, `useful_states` | parcours en largeur sur le graphe, direct ou renversé | O(\|Q\|+\|E\|) |
| `trim` | restriction aux états utiles | O(\|Q\|+\|E\|) |
| `strongly_connected_components` | Kosaraju, deux parcours en profondeur | O(\|Q\|+\|E\|) |
| `has_cycle` | arête de retour dans un DFS à trois couleurs | O(\|Q\|+\|E\|) |
| `is_finite` | suppression des ε, émondage, recherche de cycle | O(\|Q\|²\|Σ\|) |
| `accepts`, `trace`, `run` | simulation par ensembles d'états avec ε-fermeture | O(\|w\|(\|Q\|+\|E\|)) |
| `determinize` | construction des sous-ensembles accessibles | O(2^\|Q\|\|Σ\|) |
| `complete`, `complement` | état puits, puis échange des finaux | O(\|Q\|\|Σ\|) |
| `product`, `union`, `intersection`, `difference` | produit cartésien paresseux sur l'alphabet commun | O(\|Q1\|\|Q2\|\|Σ\|) |
| `minimize`, `nerode_classes` | raffinement de Moore | O(\|Q\|²\|Σ\|) |
| `distinguishable_pairs` | remplissage de table | O(\|Q\|⁴\|Σ\|) |
| `brzozowski` | miroir, déterminisation, deux fois | exponentielle au pire |
| `counterexample`, `language_equals`, `language_subset` | BFS dans le produit | O(\|Q1\|\|Q2\|\|Σ\|) |
| `to_regex` (élimination) | suppression d'états dans un GNFA normalisé | O(\|Q\|³) |
| `to_regex_arden` | système d'équations résolu par Arden | O(\|Q\|³) |
| `Regex.derivative` | dérivées de Brzozowski modulo ACI | O(n) par dérivée |
| `from_thompson` | construction de Thompson | O(n) |
| `syntactic_monoid` | fermeture des transformations du DFA minimal | O(\|M\|\|Q\|\|Σ\|) |

## Conventions

- Prédicats : `is_complete`, `is_trim`, `is_empty`, `is_finite`, `is_minimal`, `is_deterministic`.
- Calculs : `accessible_states`, `trim`, `complete`, `reverse`. Conversions : `to_regex`, `to_nfa`, `to_dfa`, `to_gnfa`, `to_grammar`.
- Alphabets différents : les opérations binaires travaillent sur l'union des alphabets.
- `minimize` et `nerode_classes` travaillent sur le DFA complet réduit aux états accessibles.
- Syntaxe des expressions régulières : `|`, `*`, `+`, `?`, parenthèses, `()` ou `ε` pour le mot vide, `∅` pour le langage vide, `\` pour échapper.
