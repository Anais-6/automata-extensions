# automata-extensions

Extension **pédagogique** de la bibliothèque [automata-lib](https://github.com/caleb531/automata) (version **9.2.0**) : 62 algorithmes de théorie des automates et des langages, écrits en Python, testés et documentés en français.

> **Projet universitaire** réalisé par Anais OUMEZIANE.# automata-extensions

Extension **pédagogique** de la bibliothèque [automata-lib](https://github.com/caleb531/automata) (version **9.2.0**) : 62 algorithmes de théorie des automates et des langages, écrits en Python, testés et documentés en français.

> **Projet universitaire** réalisé par Anais OUMEZIANE.

## Attribution et licence
Ce projet **s'appuie sur [automata-lib](https://github.com/caleb531/automata)**, bibliothèque créée par **Caleb Evans** et distribuée sous licence MIT (documentation : <https://caleb531.github.io/automata/>).

- Le code d'automata-lib **n'est jamais modifié ni copié** : il est installé comme dépendance (`automata-lib==9.2.0`) et seules des classes dérivées (`ExtendedDFA`, `ExtendedNFA`, `ExtendedGNFA`) y ajoutent des méthodes.
- Ce dépôt est distribué sous **licence MIT** (fichier [`LICENSE`](LICENSE)), qui conserve la mention de copyright de l'auteur original.

## Fonctionnalités

| Niveau | Algorithmes | Contenu |
|---|---|---|
| 1 | n° 1 à 41 | parcours, accessibilité, émondage, cycles, complétion, complémentaire, produit, équivalence, minimisation, déterminisation, élimination d'états, dessin |
| 2 | n° 42 à 54 | opérations sur les langages, quotients, dérivées de Brzozowski, Thompson, conversion automate ↔ expression régulière |
| 3 | n° 55 à 62 | grammaires, arbres de dérivation, lemme d'Arden, classes de Nerode, automate des résiduels, morphismes, monoïde de transitions et syntaxique |

Chaque algorithme est une **méthode** des classes `ExtendedDFA` / `ExtendedNFA` / `ExtendedGNFA`, ou une classe/fonction du paquet. Les automates sont **immuables** (comme dans automata-lib) : chaque opération renvoie un nouvel objet.

<details>
<summary><b>Table complète des 62 algorithmes</b></summary>

| n° | Algorithme | Méthode / classe |
|---|---|---|
| 1 | Parcours en profondeur | `dfs`, `dfs_recursive` |
| 2 | Parcours en largeur | `bfs` |
| 3–4 | États accessibles | `accessible_states`, `is_accessible` |
| 5–6 | États co-accessibles | `coaccessible_states`, `is_coaccessible` |
| 7–9 | États utiles, émondage | `useful_states`, `trim`, `is_trim` |
| 10 | Composantes fortement connexes | `strongly_connected_components` |
| 11–12 | Détection de cycles | `has_cycle`, `has_cycle_from` |
| 13–14 | Langage vide / fini / infini | `is_empty`, `is_infinite`, `is_finite` |
| 15–16 | Reconnaissance, trace | `accepts`, `trace` |
| 17–18 | Atteignabilité, prédécesseurs | `reachable_states`, `predecessors`, `ancestors` |
| 19 | Sous-automate | `subautomaton` |
| 20–21 | Complétude, complétion | `is_complete`, `complete` |
| 22 | Complémentaire | `complement` |
| 23 | Produit | `product` |
| 24 | Inclusion, disjonction | `language_subset`, `language_counterexample`, `language_disjoint` |
| 25 | Équivalence | `language_equals`, `is_equivalent`, `distinguishing_word` |
| 26 | Isomorphisme | `is_isomorphic` |
| 27–28 | Clôture par préfixe | `is_prefix_closed`, `prefix_closed_sublanguage` |
| 29–31 | États distinguables, Myhill-Nerode | `distinguishable_pairs`, `myhill_nerode_classes`, `is_minimal` |
| 32 | Minimisation (Hopcroft) | `minimize` |
| 33–35 | Déterminisme, ε-fermeture, déterminisation | `is_deterministic`, `epsilon_closure`, `determinize` |
| 36 | Miroir | `reverse` |
| 37 | Suppression des ε-transitions | `remove_epsilon` |
| 38 | Universalité | `is_universal` |
| 39 | Élimination d'états (GNFA) | `eliminate_state`, `eliminate_states` |
| 40–41 | Dessin et exports | `dot`, `svg`, `pdf`, `png`, `render`, `save`, `tikz`, `latex` |
| 42–46 | Opérations rationnelles | `union`, `intersection`, `difference`, `concatenate`, `star` |
| 47–48 | Quotients | `left_quotient`, `right_quotient` |
| 49 | Dérivées de Brzozowski | `Regex.derivative`, `Regex.derivative_closure`, `ExtendedDFA.from_derivatives` |
| 50 | Minimisation de Brzozowski | `brzozowski_minimize` |
| 51 | Thompson | `ExtendedNFA.from_thompson`, `Regex.to_nfa` |
| 52 | NFA → DFA | `nfa_to_dfa` |
| 53 | Automate → regex (élimination) | `to_regex_elimination` |
| 54 | Automate → regex (Arden) | `to_regex_arden` |
| 55 | Automate ↔ grammaire régulière | `to_right_grammar`, `to_left_grammar`, `RegularGrammar.to_nfa`, `to_dfa` |
| 56 | Arbres de dérivation | `ContextFreeGrammar.parse`, `ParseTree` |
| 57 | Lemme d'Arden | `arden_lemma`, `has_unique_solution` |
| 58 | Systèmes d'équations | `EquationSystem`, `to_equation_system`, `solve_equations` |
| 59 | Classes de Nerode | `nerode_classes`, `nerode_index`, `nerode_class`, `nerode_equivalent` |
| 60 | Automate des résiduels | `residual_automaton`, `canonical_rfsa` |
| 61 | Morphismes d'automates | `is_morphism`, `find_morphism`, `quotient`, `merge_states`, `homomorphic_image`, `project` |
| 62 | Monoïdes | `transition_monoid`, `syntactic_monoid` (`TransitionMonoid`, `SyntacticMonoid`) |

La documentation détaillée (signature, description et exemple exécutable de chaque élément) est dans le PDF [`docs/documentation.pdf`](docs/documentation.pdf).

</details>

## Installation

**Prérequis**

- Python **3.10 ou plus** (exigence d'automata-lib 9.2.0) ;
- `pip` ;
- *(optionnel, pour le dessin des automates)* [Graphviz](https://graphviz.org/download/) (programme `dot`). Pour `pdf()` / `png()` : `pdflatex` (TeX Live ou MiKTeX) et `rsvg-convert` selon le format. Sans eux, tout le reste fonctionne ; seules ces exportations sont indisponibles.

**Dépendance principale** : [`automata-lib==9.2.0`](https://pypi.org/project/automata-lib/9.2.0/) (installe aussi `networkx`, `frozendict`, `typing-extensions`, `cached-method`).

```bash
git clone https://github.com/Anais-6/automata-extensions.git
cd automata-extensions

python -m venv .venv
# Windows (PowerShell) : .venv\Scripts\Activate.ps1
# Linux / macOS        : source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

Pour lancer les tests et les notebooks : `pip install -r requirements-dev.txt`.

## Utilisation rapide

```python
from automata_extensions.fa import ExtendedDFA

# DFA : mots sur {a, b} qui se terminent par « ab »
dfa = ExtendedDFA(
    states={"q0", "q1", "q2"},
    input_symbols={"a", "b"},
    transitions={
        "q0": {"a": "q1", "b": "q0"},
        "q1": {"a": "q1", "b": "q2"},
        "q2": {"a": "q1", "b": "q0"},
    },
    initial_state="q0",
    final_states={"q2"},
)

print(dfa.accepts("aab"))                 # True
print(sorted(dfa.accessible_states()))    # ['q0', 'q1', 'q2']
print(dfa.is_complete(), dfa.is_minimal())  # True True
print(dfa.to_regex_elimination())         # expression régulière équivalente
```

### Opérations sur les langages et comparaisons

```python
from automata_extensions.fa import ExtendedDFA, ExtendedNFA

d = ExtendedDFA.from_derivatives("(a|b)*ab")   # DFA construit par dérivées
e = ExtendedNFA.from_thompson("a*")            # NFA construit par Thompson

union = d.union(e.to_dfa())
print(union.accepts("ab"))                     # True
print(d.intersection(d).language_equals(d))    # True
print(d.difference(d).is_empty())              # True
print(d.left_quotient("a").accepts("ab"))      # True
print(repr(d.distinguishing_word(e.to_dfa())))  # '' : le mot vide les sépare (a* l'accepte, pas d)
print(len(d.minimize().states))                # 3
```

### Expressions régulières

```python
from automata_extensions import Regex

r = Regex.parse("(a|b)*ab")
print(r.nullable())                       # False
print(r.derivative("a"))                  # dérivée de Brzozowski
print(len(r.derivative_closure()))        # nombre de dérivées distinctes
print(r.matches("aab"))                   # True
```

### Grammaires

```python
from automata_extensions import ContextFreeGrammar, RegularGrammar

g = ContextFreeGrammar.from_text("S -> aSb | ε")
print(g.parse("aabb") is not None)        # True : le mot est engendré

reguliere = RegularGrammar.from_text("S -> aS | bT\nT -> bT | ε")
dfa = reguliere.to_dfa()
print(dfa.accepts("aab"), dfa.accepts("a"))   # True False
```

### Nerode, résiduels, monoïde syntaxique

```python
from automata_extensions.fa import ExtendedDFA

d = ExtendedDFA.from_derivatives("(a|b)*ab")
print(d.nerode_index())                    # 3 classes d'équivalence
print(len(d.residual_automaton().states))  # 3
monoide = d.syntactic_monoid()
print(monoide.is_aperiodic(), monoide.is_commutative())
```

### Dessiner un automate

```python
from automata_extensions.fa import ExtendedDFA

d = ExtendedDFA.from_derivatives("(a|b)*ab")
d.save("mon_automate.svg")     # nécessite Graphviz
```

Dans un notebook : `display(SVG(data=d.svg()))`.

## Notebooks de démonstration

Le dossier [`notebooks/`](notebooks) contient 7 notebooks Jupyter commentés en français, **exécutés avec leurs sorties** :

| Notebook | Contenu |
|---|---|
| `01_parcours_et_analyse` | parcours, accessibilité, émondage, cycles, SCC |
| `02_transformations` | complétion, complémentaire, produit, déterminisation, minimisation |
| `03_langages_et_comparaisons` | inclusion, équivalence, isomorphisme, quotients, opérations |
| `04_regex_et_equations` | expressions régulières, dérivées, Thompson, Arden, automate → regex |
| `05_grammaires` | grammaires régulières, arbres de dérivation |
| `06_nerode_morphismes_monoides` | Nerode, résiduels, morphismes, monoïdes |
| `07_visualisation` | `dot`, `svg`, `pdf`, `png`, `tikz`, `latex` |

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

La suite (≈ 1 700 tests) compare chaque algorithme à un oracle indépendant (énumération brute de mots, comparaison avec les fonctions d'automata-lib), vérifie les cas limites, et exécute les notebooks. Les tests de dessin sont ignorés (`skipped`) si Graphviz, `pdflatex` ou `rsvg-convert` ne sont pas installés.

## Architecture

```
automata_extensions/
├── __init__.py            # exports : Regex, grammaires, monoïdes, arden
├── arden.py               # EquationSystem, arden_lemma (n° 57-58)
├── grammar.py             # Grammar, RegularGrammar, ContextFreeGrammar, ParseTree
├── monoide.py             # TransitionMonoid, SyntacticMonoid
├── regex/                 # Regex : parse, dérivées, Thompson
└── fa/
    ├── base.py            # ExtendedFA = assemblage des mixins + FA d'automata-lib
    ├── dfa.py  nfa.py  gnfa.py   # ExtendedDFA / ExtendedNFA / ExtendedGNFA
    └── mixins/
        ├── analyse.py        # parcours, accessibilité, cycles
        ├── operations.py     # complément, produit, union, étoile…
        ├── relations.py      # inclusion, équivalence, minimisation
        ├── elimination.py    # élimination d'états
        ├── vers_regex.py     # automate → expression régulière
        ├── langages.py       # regroupe résiduels, morphismes, monoïdes
        ├── conversions.py    # to_dfa, to_nfa, to_gnfa
        ├── grammaire.py      # automate → grammaire
        └── visualisation.py  # dot, svg, pdf, png, tikz
tests/                     # tests unitaires par tranche + notebooks
notebooks/                 # 7 notebooks de démonstration
docs/                      # documentation PDF
```

Chaque famille d'algorithmes est un **mixin** indépendant ; `ExtendedFA` les combine, ce qui évite un fichier monolithique et garde chaque module lisible.

## Auteur

Anais OUMEZIANE — projet universitaire. Bibliothèque d'origine : [automata-lib](https://github.com/caleb531/automata) par Caleb Evans (licence MIT).


## Attribution et licence

Ce projet **s'appuie sur [automata-lib](https://github.com/caleb531/automata)**, bibliothèque créée par **Caleb Evans** et distribuée sous licence MIT (documentation : <https://caleb531.github.io/automata/>).

- Le code d'automata-lib **n'est jamais modifié ni copié** : il est installé comme dépendance (`automata-lib==9.2.0`) et seules des classes dérivées (`ExtendedDFA`, `ExtendedNFA`, `ExtendedGNFA`) y ajoutent des méthodes.
- Ce dépôt est distribué sous **licence MIT** (fichier [`LICENSE`](LICENSE)), qui conserve la mention de copyright de l'auteur original.

## Fonctionnalités

| Niveau | Algorithmes | Contenu |
|---|---|---|
| 1 | n° 1 à 41 | parcours, accessibilité, émondage, cycles, complétion, complémentaire, produit, équivalence, minimisation, déterminisation, élimination d'états, dessin |
| 2 | n° 42 à 54 | opérations sur les langages, quotients, dérivées de Brzozowski, Thompson, conversion automate ↔ expression régulière |
| 3 | n° 55 à 62 | grammaires, arbres de dérivation, lemme d'Arden, classes de Nerode, automate des résiduels, morphismes, monoïde de transitions et syntaxique |

Chaque algorithme est une **méthode** des classes `ExtendedDFA` / `ExtendedNFA` / `ExtendedGNFA`, ou une classe/fonction du paquet. Les automates sont **immuables** (comme dans automata-lib) : chaque opération renvoie un nouvel objet.

<details>
<summary><b>Table complète des 62 algorithmes</b></summary>

| n° | Algorithme | Méthode / classe |
|---|---|---|
| 1 | Parcours en profondeur | `dfs`, `dfs_recursive` |
| 2 | Parcours en largeur | `bfs` |
| 3–4 | États accessibles | `accessible_states`, `is_accessible` |
| 5–6 | États co-accessibles | `coaccessible_states`, `is_coaccessible` |
| 7–9 | États utiles, émondage | `useful_states`, `trim`, `is_trim` |
| 10 | Composantes fortement connexes | `strongly_connected_components` |
| 11–12 | Détection de cycles | `has_cycle`, `has_cycle_from` |
| 13–14 | Langage vide / fini / infini | `is_empty`, `is_infinite`, `is_finite` |
| 15–16 | Reconnaissance, trace | `accepts`, `trace` |
| 17–18 | Atteignabilité, prédécesseurs | `reachable_states`, `predecessors`, `ancestors` |
| 19 | Sous-automate | `subautomaton` |
| 20–21 | Complétude, complétion | `is_complete`, `complete` |
| 22 | Complémentaire | `complement` |
| 23 | Produit | `product` |
| 24 | Inclusion, disjonction | `language_subset`, `language_counterexample`, `language_disjoint` |
| 25 | Équivalence | `language_equals`, `is_equivalent`, `distinguishing_word` |
| 26 | Isomorphisme | `is_isomorphic` |
| 27–28 | Clôture par préfixe | `is_prefix_closed`, `prefix_closed_sublanguage` |
| 29–31 | États distinguables, Myhill-Nerode | `distinguishable_pairs`, `myhill_nerode_classes`, `is_minimal` |
| 32 | Minimisation (Hopcroft) | `minimize` |
| 33–35 | Déterminisme, ε-fermeture, déterminisation | `is_deterministic`, `epsilon_closure`, `determinize` |
| 36 | Miroir | `reverse` |
| 37 | Suppression des ε-transitions | `remove_epsilon` |
| 38 | Universalité | `is_universal` |
| 39 | Élimination d'états (GNFA) | `eliminate_state`, `eliminate_states` |
| 40–41 | Dessin et exports | `dot`, `svg`, `pdf`, `png`, `render`, `save`, `tikz`, `latex` |
| 42–46 | Opérations rationnelles | `union`, `intersection`, `difference`, `concatenate`, `star` |
| 47–48 | Quotients | `left_quotient`, `right_quotient` |
| 49 | Dérivées de Brzozowski | `Regex.derivative`, `Regex.derivative_closure`, `ExtendedDFA.from_derivatives` |
| 50 | Minimisation de Brzozowski | `brzozowski_minimize` |
| 51 | Thompson | `ExtendedNFA.from_thompson`, `Regex.to_nfa` |
| 52 | NFA → DFA | `nfa_to_dfa` |
| 53 | Automate → regex (élimination) | `to_regex_elimination` |
| 54 | Automate → regex (Arden) | `to_regex_arden` |
| 55 | Automate ↔ grammaire régulière | `to_right_grammar`, `to_left_grammar`, `RegularGrammar.to_nfa`, `to_dfa` |
| 56 | Arbres de dérivation | `ContextFreeGrammar.parse`, `ParseTree` |
| 57 | Lemme d'Arden | `arden_lemma`, `has_unique_solution` |
| 58 | Systèmes d'équations | `EquationSystem`, `to_equation_system`, `solve_equations` |
| 59 | Classes de Nerode | `nerode_classes`, `nerode_index`, `nerode_class`, `nerode_equivalent` |
| 60 | Automate des résiduels | `residual_automaton`, `canonical_rfsa` |
| 61 | Morphismes d'automates | `is_morphism`, `find_morphism`, `quotient`, `merge_states`, `homomorphic_image`, `project` |
| 62 | Monoïdes | `transition_monoid`, `syntactic_monoid` (`TransitionMonoid`, `SyntacticMonoid`) |

La documentation détaillée (signature, description et exemple exécutable de chaque élément) est dans le PDF [`docs/documentation.pdf`](docs/documentation.pdf).

</details>

## Installation

**Prérequis**

- Python **3.10 ou plus** (exigence d'automata-lib 9.2.0) ;
- `pip` ;
- *(optionnel, pour le dessin des automates)* [Graphviz](https://graphviz.org/download/) (programme `dot`). Pour `pdf()` / `png()` : `pdflatex` (TeX Live ou MiKTeX) et `rsvg-convert` selon le format. Sans eux, tout le reste fonctionne ; seules ces exportations sont indisponibles.

**Dépendance principale** : [`automata-lib==9.2.0`](https://pypi.org/project/automata-lib/9.2.0/) (installe aussi `networkx`, `frozendict`, `typing-extensions`, `cached-method`).

```bash
git clone https://github.com/Anais-6/automata-extensions.git
cd automata-extensions

python -m venv .venv
# Windows (PowerShell) : .venv\Scripts\Activate.ps1
# Linux / macOS        : source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

Pour lancer les tests et les notebooks : `pip install -r requirements-dev.txt`.

## Utilisation rapide

```python
from automata_extensions.fa import ExtendedDFA

# DFA : mots sur {a, b} qui se terminent par « ab »
dfa = ExtendedDFA(
    states={"q0", "q1", "q2"},
    input_symbols={"a", "b"},
    transitions={
        "q0": {"a": "q1", "b": "q0"},
        "q1": {"a": "q1", "b": "q2"},
        "q2": {"a": "q1", "b": "q0"},
    },
    initial_state="q0",
    final_states={"q2"},
)

print(dfa.accepts("aab"))                 # True
print(sorted(dfa.accessible_states()))    # ['q0', 'q1', 'q2']
print(dfa.is_complete(), dfa.is_minimal())  # True True
print(dfa.to_regex_elimination())         # expression régulière équivalente
```

### Opérations sur les langages et comparaisons

```python
from automata_extensions.fa import ExtendedDFA, ExtendedNFA

d = ExtendedDFA.from_derivatives("(a|b)*ab")   # DFA construit par dérivées
e = ExtendedNFA.from_thompson("a*")            # NFA construit par Thompson

union = d.union(e.to_dfa())
print(union.accepts("ab"))                     # True
print(d.intersection(d).language_equals(d))    # True
print(d.difference(d).is_empty())              # True
print(d.left_quotient("a").accepts("ab"))      # True
print(repr(d.distinguishing_word(e.to_dfa())))  # '' : le mot vide les sépare (a* l'accepte, pas d)
print(len(d.minimize().states))                # 3
```

### Expressions régulières

```python
from automata_extensions import Regex

r = Regex.parse("(a|b)*ab")
print(r.nullable())                       # False
print(r.derivative("a"))                  # dérivée de Brzozowski
print(len(r.derivative_closure()))        # nombre de dérivées distinctes
print(r.matches("aab"))                   # True
```

### Grammaires

```python
from automata_extensions import ContextFreeGrammar, RegularGrammar

g = ContextFreeGrammar.from_text("S -> aSb | ε")
print(g.parse("aabb") is not None)        # True : le mot est engendré

reguliere = RegularGrammar.from_text("S -> aS | bT\nT -> bT | ε")
dfa = reguliere.to_dfa()
print(dfa.accepts("aab"), dfa.accepts("a"))   # True False
```

### Nerode, résiduels, monoïde syntaxique

```python
from automata_extensions.fa import ExtendedDFA

d = ExtendedDFA.from_derivatives("(a|b)*ab")
print(d.nerode_index())                    # 3 classes d'équivalence
print(len(d.residual_automaton().states))  # 3
monoide = d.syntactic_monoid()
print(monoide.is_aperiodic(), monoide.is_commutative())
```

### Dessiner un automate

```python
from automata_extensions.fa import ExtendedDFA

d = ExtendedDFA.from_derivatives("(a|b)*ab")
d.save("mon_automate.svg")     # nécessite Graphviz
```

Dans un notebook : `display(SVG(data=d.svg()))`.

## Notebooks de démonstration

Le dossier [`notebooks/`](notebooks) contient 7 notebooks Jupyter commentés en français, **exécutés avec leurs sorties** :

| Notebook | Contenu |
|---|---|
| `01_parcours_et_analyse` | parcours, accessibilité, émondage, cycles, SCC |
| `02_transformations` | complétion, complémentaire, produit, déterminisation, minimisation |
| `03_langages_et_comparaisons` | inclusion, équivalence, isomorphisme, quotients, opérations |
| `04_regex_et_equations` | expressions régulières, dérivées, Thompson, Arden, automate → regex |
| `05_grammaires` | grammaires régulières, arbres de dérivation |
| `06_nerode_morphismes_monoides` | Nerode, résiduels, morphismes, monoïdes |
| `07_visualisation` | `dot`, `svg`, `pdf`, `png`, `tikz`, `latex` |

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

La suite (≈ 1 700 tests) compare chaque algorithme à un oracle indépendant (énumération brute de mots, comparaison avec les fonctions d'automata-lib), vérifie les cas limites, et exécute les notebooks. Les tests de dessin sont ignorés (`skipped`) si Graphviz, `pdflatex` ou `rsvg-convert` ne sont pas installés.

## Architecture

```
automata_extensions/
├── __init__.py            # exports : Regex, grammaires, monoïdes, arden
├── arden.py               # EquationSystem, arden_lemma (n° 57-58)
├── grammar.py             # Grammar, RegularGrammar, ContextFreeGrammar, ParseTree
├── monoide.py             # TransitionMonoid, SyntacticMonoid
├── regex/                 # Regex : parse, dérivées, Thompson
└── fa/
    ├── base.py            # ExtendedFA = assemblage des mixins + FA d'automata-lib
    ├── dfa.py  nfa.py  gnfa.py   # ExtendedDFA / ExtendedNFA / ExtendedGNFA
    └── mixins/
        ├── analyse.py        # parcours, accessibilité, cycles
        ├── operations.py     # complément, produit, union, étoile…
        ├── relations.py      # inclusion, équivalence, minimisation
        ├── elimination.py    # élimination d'états
        ├── vers_regex.py     # automate → expression régulière
        ├── langages.py       # regroupe résiduels, morphismes, monoïdes
        ├── conversions.py    # to_dfa, to_nfa, to_gnfa
        ├── grammaire.py      # automate → grammaire
        └── visualisation.py  # dot, svg, pdf, png, tikz
tests/                     # tests unitaires par tranche + notebooks
notebooks/                 # 7 notebooks de démonstration
docs/                      # documentation PDF
```

Chaque famille d'algorithmes est un **mixin** indépendant ; `ExtendedFA` les combine, ce qui évite un fichier monolithique et garde chaque module lisible.

## Auteur

Anais OUMEZIANE — projet universitaire. Bibliothèque d'origine : [automata-lib](https://github.com/caleb531/automata) par Caleb Evans (licence MIT).
