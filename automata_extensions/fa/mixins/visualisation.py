import html
from collections import deque
from typing import Any, Iterable, Optional

from ..._core import Machine, ordered, render_dot, state_name


def _quote(value: Any) -> str:
    text = state_name(value).replace('\\', '\\\\').replace('"', '\\"')
    return '"' + text + '"'


def _tex_text(text: str) -> str:
    table = {
        '\\': '\\textbackslash{}',
        '&': '\\&',
        '%': '\\%',
        '$': '\\$',
        '#': '\\#',
        '_': '\\_',
        '{': '\\{',
        '}': '\\}',
        '~': '\\textasciitilde{}',
        '^': '\\textasciicircum{}',
    }
    return ''.join(table.get(c, c) for c in text)


def _tex_label(label: str, kind: str) -> str:
    if label == '':
        return '$\\varepsilon$'
    if kind != 'gnfa':
        return _tex_text(label)
    table = {'*': '^{*}', '|': '\\mid{}', '_': '\\_', '∅': '\\emptyset{}', 'ε': '\\varepsilon{}'}
    return '$' + ''.join(table.get(c, c) for c in label) + '$'


class VisualisationMixin:
    """Export of automata to DOT, SVG, PDF, PNG, TikZ and HTML animations."""

    __slots__ = ()

    def dot(self, highlight: Iterable[Any] = (), rankdir: str = 'LR') -> str:
        """DOT description of the automaton.

        Complexity: O(|Q| + |E|)
        """
        machine = Machine(self)
        highlight = set(highlight)
        lines = [
            'digraph automaton {',
            '  rankdir=%s;' % rankdir,
            '  node [shape=circle];',
            '  __start [shape=point, label=""];',
        ]
        for q in ordered(machine.states):
            shape = 'doublecircle' if q in machine.finals else 'circle'
            extra = ', style=filled, fillcolor="lightyellow"' if q in highlight else ''
            lines.append('  %s [shape=%s%s];' % (_quote(q), shape, extra))
        lines.append('  __start -> %s;' % _quote(machine.initial))
        grouped = {}
        for q, label, r in machine.edges:
            grouped.setdefault((q, r), []).append(label if label != '' else 'ε')
        for (q, r), labels in sorted(grouped.items(), key=repr):
            text = ', '.join(sorted(labels)).replace('\\', '\\\\').replace('"', '\\"')
            lines.append('  %s -> %s [label="%s"];' % (_quote(q), _quote(r), text))
        lines.append('}')
        return '\n'.join(lines)

    def graph(self):
        """graphviz.Source object (requires the graphviz Python package).

        Complexity: O(|Q| + |E|)
        """
        import graphviz

        return graphviz.Source(self.dot())

    def render(self, fmt: str = 'svg', path: Optional[str] = None, highlight: Iterable[Any] = ()):
        """Render with Graphviz; write to path when given and return the bytes.

        Complexity: delegated to Graphviz
        """
        data = render_dot(self.dot(highlight=highlight), fmt)
        if path is not None:
            with open(path, 'wb') as handle:
                handle.write(data)
        return data

    def svg(self, path: Optional[str] = None) -> str:
        """SVG text of the automaton.

        Complexity: delegated to Graphviz
        """
        return self.render('svg', path).decode('utf-8')

    def pdf(self, path: Optional[str] = None) -> bytes:
        """PDF bytes of the automaton.

        Complexity: delegated to Graphviz
        """
        return self.render('pdf', path)

    def png(self, path: Optional[str] = None) -> bytes:
        """PNG bytes of the automaton.

        Complexity: delegated to Graphviz
        """
        return self.render('png', path)

    def save(self, path: str) -> None:
        """Save the drawing, the format being deduced from the extension (dot, svg, pdf, png, tex).

        Complexity: delegated to Graphviz
        """
        extension = path.rsplit('.', 1)[-1].lower()
        if extension == 'dot':
            with open(path, 'w', encoding='utf-8') as handle:
                handle.write(self.dot())
        elif extension == 'tex':
            with open(path, 'w', encoding='utf-8') as handle:
                handle.write(self.latex())
        else:
            self.render(extension, path)

    def tikz(self) -> str:
        """TikZ picture generated without Graphviz (breadth-first layered layout).

        Complexity: O(|Q| + |E|)
        """
        machine = Machine(self)
        rank = {machine.initial: 0}
        queue = deque([machine.initial])
        while queue:
            q = queue.popleft()
            for r in ordered(machine.succ[q]):
                if r not in rank:
                    rank[r] = rank[q] + 1
                    queue.append(r)
        last = max(rank.values())
        for q in ordered(machine.states):
            if q not in rank:
                last += 1
                rank[q] = last
        columns = {}
        for q in ordered(machine.states):
            columns.setdefault(rank[q], []).append(q)
        ident = {}
        lines = ['\\begin{tikzpicture}[->,>=stealth,auto,node distance=2.5cm,semithick]']
        for column, members in sorted(columns.items()):
            for row, q in enumerate(members):
                ident[q] = 'n%d' % len(ident)
                options = ['state']
                if q == machine.initial:
                    options.append('initial')
                if q in machine.finals:
                    options.append('accepting')
                lines.append(
                    '  \\node[%s] (%s) at (%s,%s) {%s};'
                    % (
                        ','.join(options),
                        ident[q],
                        3 * column,
                        -2.5 * row,
                        _tex_text(state_name(q)),
                    )
                )
        grouped = {}
        for q, label, r in machine.edges:
            grouped.setdefault((q, r), []).append(_tex_label(label, machine.kind))
        if grouped:
            lines.append('  \\path')
            for (q, r), labels in sorted(grouped.items(), key=repr):
                if q == r:
                    style = '[loop above]'
                elif (r, q) in grouped:
                    style = '[bend left]'
                else:
                    style = ''
                lines.append(
                    '    (%s) edge%s node {%s} (%s)'
                    % (ident[q], style, ', '.join(sorted(labels)), ident[r])
                )
            lines.append('  ;')
        lines.append('\\end{tikzpicture}')
        return '\n'.join(lines)

    def latex(self) -> str:
        """Standalone LaTeX document containing the TikZ picture.

        Complexity: O(|Q| + |E|)
        """
        return '\n'.join(
            [
                '\\documentclass[tikz,border=5pt]{standalone}',
                '\\usetikzlibrary{automata,positioning}',
                '\\begin{document}',
                self.tikz(),
                '\\end{document}',
                '',
            ]
        )

    def animate(self, word: Iterable[str], path: Optional[str] = None) -> str:
        """Self-contained HTML page animating the simulation of a word.

        Complexity: O(|w| (|Q| + |E|)) plus the Graphviz rendering of each frame
        """
        word = list(word)
        machine, steps = self._run(word)
        frames = []
        for index, active in enumerate(steps):
            svg = render_dot(self.dot(highlight=active), 'svg').decode('utf-8')
            svg = svg[svg.index('<svg'):]
            if index == 0:
                caption = 'initial: %s' % state_name(active)
            else:
                caption = 'read %s: %s' % (html.escape(str(word[index - 1])), state_name(active))
            if index == len(steps) - 1:
                caption += ' &rarr; ' + ('accept' if active & machine.finals else 'reject')
            frames.append(
                '<div class="frame" style="display:none">%s<p>%s</p></div>' % (svg, caption)
            )
        page = (
            '<!DOCTYPE html><html><head><meta charset="utf-8"><title>Animation</title></head>'
            '<body><h3>Word: %s</h3>%s'
            '<button onclick="move(-1)">Previous</button> '
            '<button onclick="move(1)">Next</button>'
            '<script>var i=0;var f=document.getElementsByClassName("frame");'
            'function show(){for(var k=0;k<f.length;k++){f[k].style.display=k===i?"block":"none";}}'
            'function move(d){i=Math.max(0,Math.min(f.length-1,i+d));show();}show();</script>'
            '</body></html>'
        ) % (html.escape(''.join(map(str, word)) or 'ε'), ''.join(frames))
        if path is not None:
            with open(path, 'w', encoding='utf-8') as handle:
                handle.write(page)
        return page
