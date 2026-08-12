"""Generic fixed-expert refinement ranked by native present-class macro F1."""

from .m_expert_refine_solver import MExpertRefineSolver


class ExpertRefineSolver(MExpertRefineSolver):
    """Reuse the proven fixed-expert loop with the expert name from YAML."""

    def fit(self):
        name = self.cfg.yaml_cfg.get("refine_expert", "x")
        if name not in ("x", "m"):
            raise ValueError("refine_expert must be x or m")
        print(f"Start frozen-backbone {name.upper()}-expert refinement")
        return super().fit()
