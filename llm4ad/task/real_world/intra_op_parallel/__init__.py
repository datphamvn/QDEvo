# Intra-Op Parallel Evaluator Module
# Constructive heuristic approach for ML model sharding optimization

from .evaluation import IntraOpParallelEvaluation
from .template import template_program, task_description

__all__ = ['IntraOpParallelEvaluation', 'template_program', 'task_description']