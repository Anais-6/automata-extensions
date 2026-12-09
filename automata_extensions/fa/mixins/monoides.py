"""Monoïde de transition et monoïde syntaxique (n°62).

Fine couche au-dessus de ``automata_extensions.monoide`` : les calculs
sont dans ``TransitionMonoid`` et ``SyntacticMonoid``.

Référence : J.-É. Pin, *Mathematical Foundations of Automata Theory*,
chapitre IV.
"""


class MonoidesMixin:
    """Monoïdes induits par les mots (n°62)."""

    def transition_monoid(self):
        """Monoïde de transition de l'automate (n°62).

        Chaque mot induit une transformation des états du DFA complet
        associé ; ces transformations, composées, forment un monoïde.

        Returns
        -------
        TransitionMonoid
            Éléments désignés par leur plus petit mot ; ``identity`` est
            le mot vide.

        Complexity
        ----------
        O(m · |Σ| · |Q|) pour m éléments.

        References
        ----------
        J.-É. Pin, Mathematical Foundations of Automata Theory, ch. IV.
        """
        from ...monoide import TransitionMonoid

        return TransitionMonoid.of(self)

    def syntactic_monoid(self):
        """Monoïde syntaxique du langage reconnu (n°62).

        Monoïde de transition du DFA minimal : u et v sont identifiés
        quand xuy ∈ L ⇔ xvy ∈ L pour tous mots x et y.

        Returns
        -------
        SyntacticMonoid

        Complexity
        ----------
        Minimisation, puis O(m · |Σ| · n) pour n classes de Nerode.

        References
        ----------
        J.-É. Pin, Mathematical Foundations of Automata Theory, ch. IV.
        """
        from ...monoide import SyntacticMonoid

        return SyntacticMonoid.of(self)
