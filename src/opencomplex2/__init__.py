"""Local inference with the OpenComplex2 foundation model for chains and assemblies."""

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

from .inputs import DNA, RNA, Chain, Complex, Ligand, Protein, Target
from .options import InferenceOptions, parse_spread

try:
    __version__ = version("opencomplex2")
except PackageNotFoundError:
    __version__ = "unknown"  # A source checkout without installation metadata.

__all__ = [
    "DNA",
    "RNA",
    "Atom",
    "Chain",
    "Complex",
    "InferenceOptions",
    "Ligand",
    "MSASearch",
    "Metrics",
    "Model",
    "Prediction",
    "PredictionSummary",
    "Protein",
    "Target",
    "__version__",
    "load_model",
    "parse_spread",
]

if TYPE_CHECKING:
    from .model import Model, load_model
    from .msa import MSASearch
    from .prediction import Atom, Metrics, Prediction, PredictionSummary
else:

    def __getattr__(name: str) -> object:
        """Keep CLI help and input validation independent of numerical libraries."""
        if name in ("Model", "load_model"):
            from . import model

            return getattr(model, name)
        if name == "MSASearch":
            from .msa import MSASearch

            return MSASearch
        if name in ("Atom", "Metrics", "Prediction", "PredictionSummary"):
            from . import prediction

            return getattr(prediction, name)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__))
