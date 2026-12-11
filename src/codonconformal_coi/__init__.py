"""CodonConformal-COI: codon-aware anchoring, risk-calibrated assignment and NUMT screening for beetle COI reads."""

__version__ = "1.0.0"

from .pipeline import ClassifierSettings, ReferenceData, classify  # noqa: E402

__all__ = ["ClassifierSettings", "ReferenceData", "classify", "__version__"]
