from typing import Any, Dict

from automata.fa.fa import FA

from .mixins.algebre import AlgebreMixin
from .mixins.analyse import AnalyseMixin
from .mixins.conversions import ConversionMixin
from .mixins.elimination import EliminationMixin
from .mixins.grammaire import GrammaireMixin
from .mixins.langages import LangagesMixin
from .mixins.operations import OperationsMixin
from .mixins.relations import RelationsMixin
from .mixins.visualisation import VisualisationMixin


class ExtendedFA(
    AnalyseMixin,
    OperationsMixin,
    RelationsMixin,
    EliminationMixin,
    LangagesMixin,
    ConversionMixin,
    AlgebreMixin,
    GrammaireMixin,
    VisualisationMixin,
    FA,
):
    """Common base of ExtendedDFA, ExtendedNFA and ExtendedGNFA."""

    @property
    def input_parameters(self) -> Dict[str, Any]:
        """Paramètres publics du constructeur (copie, pickle, repr).

        automata-lib les lit dans ``self.__slots__`` : or une sous-classe
        qui déclare ``__slots__ = ()`` masque ceux de DFA, NFA ou GNFA, et
        ``copy.deepcopy``, ``pickle`` et ``copy()`` recréent alors un
        automate vide. On remonte donc la hiérarchie jusqu'à la première
        classe qui déclare de vrais attributs.
        """
        names: Any = ()
        for cls in type(self).__mro__:
            names = cls.__dict__.get("__slots__", ())
            if isinstance(names, str):
                names = (names,)
            if names:
                break
        return {
            name: getattr(self, name)
            for name in names
            if not name.startswith("_")
        }
