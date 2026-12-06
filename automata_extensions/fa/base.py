from automata.fa.fa import FA

from .mixins.algebre import AlgebreMixin
from .mixins.analyse import AnalyseMixin
from .mixins.conversions import ConversionMixin
from .mixins.grammaire import GrammaireMixin
from .mixins.operations import OperationsMixin
from .mixins.relations import RelationsMixin
from .mixins.visualisation import VisualisationMixin


class ExtendedFA(
    AnalyseMixin,
    OperationsMixin,
    RelationsMixin,
    ConversionMixin,
    AlgebreMixin,
    GrammaireMixin,
    VisualisationMixin,
    FA,
):
    """Common base of ExtendedDFA, ExtendedNFA and ExtendedGNFA."""
