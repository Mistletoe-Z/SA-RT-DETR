"""X small-object specialist solver with macro-F1 checkpoint selection."""

from .m_expert_refine_solver import MExpertRefineSolver


class XSmallObjectRefineSolver(MExpertRefineSolver):
    """Use the proven fixed-expert macro-F1/FDR selection loop."""

    def fit(self):
        print("Start X small-object confidence and macro-class refinement")
        return super().fit()
