""""Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

from ._solver import BaseSolver
from .clas_solver import ClasSolver
from .det_solver import DetSolver
from .expert_adapt_solver import ExpertAdaptSolver
from .m_expert_refine_solver import MExpertRefineSolver
from .m_expert_output_distill_solver import MExpertOutputDistillSolver
from .expert_refine_solver import ExpertRefineSolver
from .router_refine_solver import RouterRefineSolver
from .x_small_object_refine_solver import XSmallObjectRefineSolver
from .x_semantic_solver import XSemanticSolver

from typing import Dict

TASKS: Dict[str, BaseSolver] = {
    'classification': ClasSolver,
    'detection': DetSolver,
    'expert_adaptation': ExpertAdaptSolver,
    'm_expert_refinement': MExpertRefineSolver,
    'm_expert_output_distillation': MExpertOutputDistillSolver,
    'expert_refinement': ExpertRefineSolver,
    'router_refinement': RouterRefineSolver,
    'x_small_object_refinement': XSmallObjectRefineSolver,
    'x_semantic_refinement': XSemanticSolver,
}
