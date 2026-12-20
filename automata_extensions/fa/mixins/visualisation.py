"""Export et visualisation des automates (n°40 et 41).

- n°40 : description DOT (langage de Graphviz) ;
- n°41 : SVG, PDF, PNG (via l'exécutable ``dot`` de Graphviz), et exports
  natifs, sans Graphviz : SVG (``svg(engine="native")``), TikZ et document
  LaTeX.

Les états sont dessinés par couches : une couche par distance (en
parcours en largeur) à l'état initial.

Référence : documentation de Graphviz (langage DOT) et manuel de TikZ
(bibliothèque ``automata``).
"""

import html
import math
import os
import re
import shutil
import subprocess
from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
from xml.sax.saxutils import escape

from automata.fa.gnfa import GNFA

State = Any
EPSILON = ""
RANKDIRS = ("LR", "RL", "TB", "BT")
FORMATS = ("svg", "pdf", "png", "jpg", "ps")
WINDOWS_DOT = (
    r"C:\Program Files\Graphviz\bin\dot.exe",
    r"C:\Program Files (x86)\Graphviz\bin\dot.exe",
)


class GraphvizNotFoundError(RuntimeError):
    """L'exécutable ``dot`` de Graphviz est introuvable."""


# ---------------------------------------------------------------------------
# Noms et ordre des états
# ---------------------------------------------------------------------------

def _name(state: State) -> str:
    """Nom affichable d'un état (ensembles et tuples sont développés)."""
    if isinstance(state, (frozenset, set)):
        if not state:
            return "∅"
        return "{" + ", ".join(sorted(map(_name, state), key=_natural)) + "}"
    if isinstance(state, tuple):
        return "(" + ", ".join(map(_name, state)) + ")"
    return str(state)


def _natural(text: str) -> Tuple:
    """Clé de tri naturel : « q2 » avant « q10 »."""
    return tuple(
        int(part) if index % 2 else part
        for index, part in enumerate(re.split(r"(\d+)", text))
    )


def _ordered(states: Iterable[State]) -> List[State]:
    return sorted(states, key=lambda q: (_natural(_name(q)), repr(q)))


def _find_dot() -> Optional[str]:
    """Chemin de l'exécutable ``dot``, ou None."""
    found = shutil.which("dot")
    if found:
        return found
    for candidate in WINDOWS_DOT:
        if shutil.which(candidate):
            return candidate
    return None


# ---------------------------------------------------------------------------
# Échappements
# ---------------------------------------------------------------------------

def _dot_quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _tex_text(text: str) -> str:
    table = {
        "\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", "$": "\\$",
        "#": "\\#", "_": "\\_", "{": "\\{", "}": "\\}",
        "~": "\\textasciitilde{}", "^": "\\textasciicircum{}",
        "∅": "$\\emptyset$", "ε": "$\\varepsilon$",
    }
    return "".join(table.get(c, c) for c in text)


def _tex_label(label: str, generalized: bool) -> str:
    if label == EPSILON:
        return "$\\varepsilon$"
    if not generalized:
        return _tex_text(label)
    table = {"*": "^{*}", "|": "\\mid{}", "?": "^{?}", "_": "\\_"}
    return "$" + "".join(table.get(c, c) for c in label) + "$"


class VisualisationMixin:
    """Export d'un automate en DOT, SVG, PDF, PNG, TikZ et animation."""

    # ------------------------------------------------------------------
    # Vue commune
    # ------------------------------------------------------------------

    def _grouped_edges(self) -> Dict[Tuple[State, State], List[str]]:
        """Étiquettes (triées) regroupées par couple (source, cible)."""
        grouped: Dict[Tuple[State, State], List[str]] = {}
        for source, label, target in self._edges():
            grouped.setdefault((source, target), []).append(
                label if label != EPSILON else "ε"
            )
        return {key: sorted(set(grouped[key])) for key in grouped}

    def _sorted_pairs(self, grouped: Dict) -> List[Tuple[State, State]]:
        return sorted(
            grouped,
            key=lambda e: (_natural(_name(e[0])), _natural(_name(e[1])),
                           repr(e)),
        )

    def _highlighted(self, highlight: Any) -> frozenset:
        """États à surligner (un état seul ou un itérable d'états)."""
        try:
            single = highlight in self.states
        except TypeError:
            single = False
        chosen = [highlight] if single else list(highlight)
        for state in chosen:
            if state not in self.states:
                raise ValueError(f"État inconnu : {state!r}")
        return frozenset(chosen)

    def _layers(self) -> Dict[State, Tuple[int, int]]:
        """Position (colonne, ligne) de chaque état : couches du BFS."""
        successors: Dict[State, List[State]] = {}
        for source, _, target in self._edges():
            successors.setdefault(source, []).append(target)
        column = {self.initial_state: 0}
        queue = deque([self.initial_state])
        while queue:
            state = queue.popleft()
            for target in _ordered(set(successors.get(state, []))):
                if target not in column:
                    column[target] = column[state] + 1
                    queue.append(target)
        last = max(column.values())
        for state in _ordered(self.states):
            if state not in column:
                last += 1
                column[state] = last
        rows: Dict[int, int] = {}
        position: Dict[State, Tuple[int, int]] = {}
        for state in _ordered(self.states):
            row = rows.get(column[state], 0)
            rows[column[state]] = row + 1
            position[state] = (column[state], row)
        return position

    # ------------------------------------------------------------------
    # 40. Export DOT
    # ------------------------------------------------------------------

    def dot(
        self, highlight: Iterable[State] = (), rankdir: str = "LR"
    ) -> str:
        """Décrire l'automate dans le langage DOT de Graphviz (n°40).

        Chaque état est un cercle (double pour un état final) ; l'état
        initial est désigné par une flèche partant d'un point invisible ;
        les transitions entre une même paire d'états sont regroupées sur
        une seule arête dont l'étiquette liste les symboles triés
        (``ε`` pour une ε-transition). Les états surlignés sont remplis de
        jaune clair. Les noms d'états de type ensemble ou tuple sont
        affichés en notation mathématique.

        Parameters
        ----------
        highlight : états à surligner (un état ou un itérable d'états).
        rankdir : sens du dessin : ``LR``, ``RL``, ``TB`` ou ``BT``.

        Returns
        -------
        str
            Texte DOT, sans modifier l'automate.

        Raises
        ------
        ValueError
            Si ``rankdir`` est invalide ou si un état surligné est
            inconnu.

        Complexity
        ----------
        O(|Q| log |Q| + |E| log |E|)

        References
        ----------
        Documentation de Graphviz, « The DOT language ».
        """
        if rankdir not in RANKDIRS:
            raise ValueError(f"rankdir doit être dans {RANKDIRS}")
        marked = self._highlighted(highlight)
        names = {_name(q) for q in self.states}
        start = "__start"
        while start in names:
            start += "_"
        finals = self._finals()
        lines = [
            "digraph automaton {",
            f"  rankdir={rankdir};",
            "  node [shape=circle];",
            f'  {start} [shape=point, label=""];',
        ]
        for state in _ordered(self.states):
            shape = "doublecircle" if state in finals else "circle"
            extra = (
                ', style=filled, fillcolor="lightyellow"'
                if state in marked else ""
            )
            lines.append(
                f"  {_dot_quote(_name(state))} [shape={shape}{extra}];"
            )
        lines.append(f"  {start} -> {_dot_quote(_name(self.initial_state))};")
        grouped = self._grouped_edges()
        for source, target in self._sorted_pairs(grouped):
            text = ", ".join(grouped[(source, target)])
            lines.append(
                f"  {_dot_quote(_name(source))} -> "
                f"{_dot_quote(_name(target))} "
                f"[label={_dot_quote(text)}];"
            )
        lines.append("}")
        return "\n".join(lines)

    def graph(self):
        """Objet ``graphviz.Source`` du dessin (paquet Python ``graphviz``).

        Returns
        -------
        graphviz.Source

        Raises
        ------
        ImportError
            Si le paquet ``graphviz`` n'est pas installé.

        Complexity
        ----------
        O(|Q| + |E|)
        """
        try:
            import graphviz
        except ImportError as error:
            raise ImportError(
                "Le paquet Python 'graphviz' est requis : "
                "pip install graphviz"
            ) from error
        return graphviz.Source(self.dot())

    # ------------------------------------------------------------------
    # 41. Export SVG / PDF / PNG / TikZ
    # ------------------------------------------------------------------

    def render(
        self,
        fmt: str = "svg",
        path: Optional[str] = None,
        highlight: Iterable[State] = (),
        rankdir: str = "LR",
    ) -> bytes:
        """Dessiner l'automate avec l'exécutable ``dot`` de Graphviz (n°41).

        Parameters
        ----------
        fmt : ``svg``, ``pdf``, ``png``, ``jpg`` ou ``ps``.
        path : fichier de sortie (optionnel).
        highlight, rankdir : voir ``dot``.

        Returns
        -------
        bytes
            Contenu du fichier produit par Graphviz.

        Raises
        ------
        ValueError
            Format inconnu.
        GraphvizNotFoundError
            Si ``dot`` est introuvable (installer Graphviz).
        RuntimeError
            Si Graphviz échoue.

        Complexity
        ----------
        Délégué à Graphviz.

        References
        ----------
        Documentation de Graphviz, ``dot -T``.
        """
        fmt = fmt.lower()
        if fmt not in FORMATS:
            raise ValueError(f"Format inconnu : {fmt!r} (voir {FORMATS})")
        source = self.dot(highlight=highlight, rankdir=rankdir)
        executable = _find_dot()
        if executable is None:
            raise GraphvizNotFoundError(
                "Graphviz est introuvable : installez-le "
                "(winget install Graphviz.Graphviz) ou utilisez "
                "svg(engine='native') / tikz()."
            )
        result = subprocess.run(
            [executable, f"-T{fmt}"],
            input=source.encode("utf-8"),
            capture_output=True,
            timeout=60,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "Graphviz a échoué : "
                + result.stderr.decode("utf-8", "replace")
            )
        if path is not None:
            with open(path, "wb") as handle:
                handle.write(result.stdout)
        return result.stdout

    def svg(
        self,
        path: Optional[str] = None,
        highlight: Iterable[State] = (),
        engine: str = "auto",
    ) -> str:
        """Texte SVG de l'automate (n°41).

        Parameters
        ----------
        path : fichier de sortie (optionnel).
        highlight : états à surligner.
        engine : ``graphviz`` (exige ``dot``), ``native`` (dessin par
            couches écrit ici, sans Graphviz) ou ``auto`` (Graphviz s'il
            est installé, sinon natif).

        Returns
        -------
        str
            Document SVG.

        Raises
        ------
        ValueError
            Moteur inconnu.
        GraphvizNotFoundError
            Avec ``engine="graphviz"`` si ``dot`` est introuvable.

        Complexity
        ----------
        O(|Q|² + |E|) en natif ; délégué à Graphviz sinon.
        """
        if engine not in ("auto", "graphviz", "native"):
            raise ValueError("engine doit être auto, graphviz ou native")
        if engine == "auto":
            engine = "graphviz" if _find_dot() else "native"
        if engine == "graphviz":
            text = self.render("svg", highlight=highlight).decode("utf-8")
        else:
            text = self._native_svg(self._highlighted(highlight))
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        return text

    def pdf(self, path: Optional[str] = None) -> bytes:
        """Octets du PDF de l'automate, produit par Graphviz (n°41).

        Complexity
        ----------
        Délégué à Graphviz.
        """
        return self.render("pdf", path)

    def png(self, path: Optional[str] = None) -> bytes:
        """Octets du PNG de l'automate, produit par Graphviz (n°41).

        Complexity
        ----------
        Délégué à Graphviz.
        """
        return self.render("png", path)

    def save(self, path: Union[str, os.PathLike]) -> None:
        """Enregistrer le dessin ; le format suit l'extension du fichier.

        Extensions : ``dot``, ``tex`` (document LaTeX), ``svg``, ``pdf``,
        ``png``, ``jpg``, ``ps``.

        Raises
        ------
        ValueError
            Extension inconnue.

        Complexity
        ----------
        O(|Q|² + |E|), ou délégué à Graphviz.
        """
        path = os.fspath(path)
        extension = path.rsplit(".", 1)[-1].lower() if "." in path else ""
        if extension == "dot":
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(self.dot())
        elif extension == "tex":
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(self.latex())
        elif extension == "svg":
            self.svg(path)
        elif extension in FORMATS:
            self.render(extension, path)
        else:
            raise ValueError(f"Extension non gérée : {extension!r}")

    # ------------------------------------------------------------------
    # SVG natif
    # ------------------------------------------------------------------

    def _native_svg(self, marked: frozenset) -> str:
        """SVG dessiné sans Graphviz (couches du parcours en largeur)."""
        position = self._layers()
        finals = self._finals()
        longest = max(len(_name(q)) for q in self.states)
        radius = max(24.0, 4.2 * longest + 6)
        step_x = max(150.0, 2 * radius + 90)
        step_y = max(110.0, 2 * radius + 60)
        margin_x, margin_y = 70.0, 100.0
        centre = {
            q: (margin_x + c * step_x, margin_y + r * step_y)
            for q, (c, r) in position.items()
        }
        width = 2 * margin_x + max(c for c, _ in position.values()) * step_x
        height = margin_y + 110 + max(r for _, r in position.values()) * step_y
        out = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" '
            f'height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}">',
            "<defs>",
            '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
            'markerWidth="8" markerHeight="8" orient="auto">'
            '<path d="M0,0 L10,5 L0,10 z" fill="black"/></marker>',
            "</defs>",
            '<g font-family="monospace" font-size="14" '
            'text-anchor="middle" fill="black" stroke="black">',
        ]
        x0, y0 = centre[self.initial_state]
        out.append(
            f'<line class="start" x1="{x0 - radius - 40:.1f}" y1="{y0:.1f}" '
            f'x2="{x0 - radius:.1f}" y2="{y0:.1f}" '
            'marker-end="url(#arrow)"/>'
        )
        grouped = self._grouped_edges()
        for source, target in self._sorted_pairs(grouped):
            mutual = (target, source) in grouped and source != target
            out.extend(self._svg_edge(
                source, target, ", ".join(grouped[(source, target)]),
                centre, radius, mutual,
                self._loop_side(source, grouped, centre),
            ))
        for state in _ordered(self.states):
            x, y = centre[state]
            fill = "#ffffe0" if state in marked else "white"
            out.append(
                f'<circle class="state" cx="{x:.1f}" cy="{y:.1f}" '
                f'r="{radius:.1f}" fill="{fill}"/>'
            )
            if state in finals:
                out.append(
                    f'<circle class="final" cx="{x:.1f}" cy="{y:.1f}" '
                    f'r="{radius - 5:.1f}" fill="none"/>'
                )
            out.append(
                f'<text class="name" x="{x:.1f}" y="{y + 5:.1f}" '
                f'stroke="none">{escape(_name(state))}</text>'
            )
        out.extend(["</g>", "</svg>", ""])
        return "\n".join(out)

    def _svg_edge(
        self,
        source: State,
        target: State,
        text: str,
        centre: Dict[State, Tuple[float, float]],
        radius: float,
        mutual: bool,
        side: int,
    ) -> List[str]:
        """Éléments SVG d'une arête (droite, courbe ou boucle)."""
        (x1, y1), (x2, y2) = centre[source], centre[target]
        if source == target:
            edge_y = y1 + side * (radius - 3)
            far_y = y1 + side * (radius + 60)
            d = (
                f"M{x1 - 12:.1f},{edge_y:.1f} "
                f"C{x1 - 40:.1f},{far_y:.1f} {x1 + 40:.1f},{far_y:.1f} "
                f"{x1 + 12:.1f},{edge_y:.1f}"
            )
            lx = x1
            ly = y1 - radius - 48 if side < 0 else y1 + radius + 58
        else:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            length = math.hypot(x2 - x1, y2 - y1)
            nx, ny = (y1 - y2) / length, (x2 - x1) / length
            offset = 0.0
            if mutual:
                offset = 30.0
            elif self._crosses(source, target, centre, radius):
                offset = 45.0
            cx, cy = mx + nx * offset * 2, my + ny * offset * 2
            sx, sy = self._toward((x1, y1), (cx, cy), radius)
            ex, ey = self._toward((x2, y2), (cx, cy), radius + 2)
            d = f"M{sx:.1f},{sy:.1f} Q{cx:.1f},{cy:.1f} {ex:.1f},{ey:.1f}"
            lx = (sx + 2 * cx + ex) / 4
            ly = (sy + 2 * cy + ey) / 4 - 7
        return [
            f'<path class="edge" d="{d}" fill="none" '
            'marker-end="url(#arrow)"/>',
            f'<text class="label" x="{lx:.1f}" y="{ly:.1f}" '
            f'stroke="none">{escape(text)}</text>',
        ]

    @staticmethod
    def _loop_side(
        state: State,
        grouped: Dict[Tuple[State, State], List[str]],
        centre: Dict[State, Tuple[float, float]],
    ) -> int:
        """Côté d'une boucle : -1 (au-dessus) sauf si les voisins y sont."""
        above = 0.0
        for source, target in grouped:
            if source != target and state in (source, target):
                other = target if source == state else source
                above += centre[other][1] - centre[state][1]
        return 1 if above < 0 else -1

    @staticmethod
    def _toward(
        origin: Tuple[float, float], goal: Tuple[float, float], radius: float
    ) -> Tuple[float, float]:
        """Point du cercle centré en ``origin`` dans la direction ``goal``."""
        dx, dy = goal[0] - origin[0], goal[1] - origin[1]
        length = math.hypot(dx, dy) or 1.0
        return (
            origin[0] + radius * dx / length,
            origin[1] + radius * dy / length,
        )

    @staticmethod
    def _crosses(
        source: State,
        target: State,
        centre: Dict[State, Tuple[float, float]],
        radius: float,
    ) -> bool:
        """Le segment source-cible traverse-t-il un autre état ?"""
        (x1, y1), (x2, y2) = centre[source], centre[target]
        length2 = (x2 - x1) ** 2 + (y2 - y1) ** 2
        for state, (px, py) in centre.items():
            if state in (source, target):
                continue
            t = ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / length2
            if 0 < t < 1:
                qx, qy = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
                if math.hypot(px - qx, py - qy) < radius + 6:
                    return True
        return False

    # ------------------------------------------------------------------
    # TikZ et LaTeX (natifs)
    # ------------------------------------------------------------------

    def tikz(self) -> str:
        """Figure TikZ de l'automate, sans Graphviz (n°41).

        Les états sont placés par couches (parcours en largeur) ; il faut
        charger ``\\usetikzlibrary{automata}`` pour compiler (voir
        ``latex``). Pour un GNFA, les étiquettes sont écrites en mode
        mathématique.

        Returns
        -------
        str
            Environnement ``tikzpicture``.

        Complexity
        ----------
        O(|Q| log |Q| + |E| log |E|)

        References
        ----------
        Manuel de TikZ/PGF, bibliothèque ``automata``.
        """
        position = self._layers()
        finals = self._finals()
        ident: Dict[State, str] = {}
        lines = [
            "\\begin{tikzpicture}"
            "[->,>=stealth,auto,node distance=2.5cm,semithick]"
        ]
        for state in sorted(position, key=lambda q: (position[q][0],
                                                     position[q][1])):
            column, row = position[state]
            ident[state] = f"n{len(ident)}"
            options = ["state"]
            if state == self.initial_state:
                options.append("initial")
            if state in finals:
                options.append("accepting")
            lines.append(
                f"  \\node[{','.join(options)}] ({ident[state]}) "
                f"at ({3 * column},{-2.5 * row if row else 0:g}) "
                f"{{{_tex_text(_name(state))}}};"
            )
        generalized = isinstance(self, GNFA)
        grouped: Dict[Tuple[State, State], List[str]] = {}
        for source, label, target in self._edges():
            grouped.setdefault((source, target), []).append(label)
        if grouped:
            lines.append("  \\path")
            for source, target in self._sorted_pairs(grouped):
                labels = sorted(set(grouped[(source, target)]))
                if source == target:
                    style = "[loop above]"
                elif (target, source) in grouped:
                    style = "[bend left]"
                else:
                    style = ""
                text = ", ".join(_tex_label(x, generalized) for x in labels)
                lines.append(
                    f"    ({ident[source]}) edge{style} node {{{text}}} "
                    f"({ident[target]})"
                )
            lines.append("  ;")
        lines.append("\\end{tikzpicture}")
        return "\n".join(lines)

    def latex(self) -> str:
        """Document LaTeX autonome contenant la figure TikZ (n°41).

        Complexity
        ----------
        O(|Q| log |Q| + |E| log |E|)
        """
        return "\n".join([
            "\\documentclass[tikz,border=5pt]{standalone}",
            "\\usetikzlibrary{automata,positioning}",
            "\\begin{document}",
            self.tikz(),
            "\\end{document}",
            "",
        ])

    # ------------------------------------------------------------------
    # Animation HTML
    # ------------------------------------------------------------------

    def animate(self, word: Iterable[str], path: Optional[str] = None) -> str:
        """Page HTML autonome animant la lecture d'un mot.

        Chaque image est le SVG de l'automate (Graphviz s'il est installé,
        sinon natif) avec les états actifs surlignés.

        Parameters
        ----------
        word : mot à lire (chaîne ou suite de symboles).
        path : fichier HTML de sortie (optionnel).

        Returns
        -------
        str
            Page HTML.

        Complexity
        ----------
        O(|w| (|Q| + |E|)) plus le dessin de chaque image.
        """
        letters = "".join(word)
        steps = self._run(letters)
        finals = self._finals()
        frames = []
        for index, active in enumerate(steps):
            shown = [q for q in _ordered(self.states) if q in active]
            svg = self.svg(highlight=shown)
            svg = svg[svg.index("<svg"):]
            states = ", ".join(map(_name, shown)) or "∅"
            if index == 0:
                caption = f"initial : {states}"
            else:
                caption = f"lu {letters[index - 1]} : {states}"
            if index == len(steps) - 1:
                verdict = "accepté" if active & finals else "rejeté"
                caption += f" → {verdict}"
            frames.append(
                '<div class="frame" style="display:none">'
                f"{svg}<p>{html.escape(caption)}</p></div>"
            )
        page = (
            '<!DOCTYPE html><html><head><meta charset="utf-8">'
            "<title>Animation</title></head>"
            f"<body><h3>Mot : {html.escape(letters or 'ε')}</h3>"
            f"{''.join(frames)}"
            '<button onclick="move(-1)">Précédent</button> '
            '<button onclick="move(1)">Suivant</button>'
            '<script>var i=0;var f=document.getElementsByClassName'
            '("frame");function show(){for(var k=0;k<f.length;k++)'
            '{f[k].style.display=k===i?"block":"none";}}'
            "function move(d){i=Math.max(0,Math.min(f.length-1,i+d));"
            "show();}show();</script></body></html>"
        )
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(page)
        return page
