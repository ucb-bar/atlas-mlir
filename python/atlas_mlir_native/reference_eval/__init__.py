"""Conservative source-trace evaluation.

Inputs are source graph records, placement metadata, and unchanged tensor
bytes, never emitted programs or compiler results. Family rows and layout
rules are shared with the compiler. See :mod:`.evaluator` for the admitted
subset.
"""

from .evaluator import EvaluationError, EvaluationResult, Tensor, evaluate, inspect_ops

__all__ = ["EvaluationError", "EvaluationResult", "Tensor", "evaluate", "inspect_ops"]
