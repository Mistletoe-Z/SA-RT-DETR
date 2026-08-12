"""Output-distillation M solver using the existing specialist selection rule."""

from .m_expert_refine_solver import MExpertRefineSolver

__all__ = ["MExpertOutputDistillSolver"]


class MExpertOutputDistillSolver(MExpertRefineSolver):
    """Same fixed-threshold macro-F1/FDR selection as M refinement.

    This intentionally reuses only the proven single-card specialist loop;
    the model, criterion, configuration, and output directory are separate.
    """

    def fit(self):
        print("Start frozen-backbone M output-distillation")
        return super().fit()
