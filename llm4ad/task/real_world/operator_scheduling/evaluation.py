# Module Name: OperatorSchedulingEvaluation
# Last Revision: 2025
# Description: Evaluates heuristic algorithms for Operator Scheduling in HLS.
#              Given a CDFG with operations and dependencies, the goal is to find
#              a schedule that minimizes latency while respecting resource constraints.
#              This module is designed for the LLM4AD framework.
#
# Parameters:
#    - timeout_seconds: Maximum allowed time (in seconds) for the evaluation process: int (default: 60).
#    - n_instance: Number of problem instances to evaluate: int (default: None = all).
#    - data_dir: Directory containing JSON files: str (default: None).
#    - file_paths: List of file paths from HuggingFace dataset: List[str] (default: None).
#
# References:
#   - Operator Scheduling problem from HeuriGym benchmark
#   - Based on LLM4AD framework (https://github.com/Optima-CityU/llm4ad)
#   - Jason Cong, Zhiru Zhang, "An Efficient and Versatile Scheduling Algorithm 
#     Based on SDC Formulation", DAC 2006.
#
# ------------------------------- Copyright --------------------------------
# Copyright (c) 2025 Optima Group.
#
# Permission is granted to use the LLM4AD platform for research purposes.
# All publications, software, or other works that utilize this platform
# or any part of its codebase must acknowledge the use of "LLM4AD" and
# cite the following reference:
#
# Fei Liu, Rui Zhang, Zhuoliang Xie, Rui Sun, Kai Li, Xi Lin, Zhenkun Wang,
# Zhichao Lu, and Qingfu Zhang, "LLM4AD: A Platform for Algorithm Design
# with Large Language Model," arXiv preprint arXiv:2412.17287 (2024).
#
# For inquiries regarding commercial use or licensing, please contact
# http://www.llm4ad.com/contact.html
# --------------------------------------------------------------------------

from __future__ import annotations
import time
import copy
from typing import Any, List, Optional, Tuple
import numpy as np

from llm4ad.base import Evaluation

from .get_instance import GetData
from .template import template_program, task_description
from .scheduler import list_schedule, verify_schedule, evaluate_schedule
from .data_structures import SchedulingProblem, Schedule

__all__ = ['OperatorSchedulingEvaluation']


class OperatorSchedulingEvaluation(Evaluation):
    """Evaluator for Operator Scheduling problem."""

    def __init__(
        self,
        timeout_seconds: int = 60,
        n_instance: Optional[int] = None,
        data_dir: Optional[str] = None,
        file_paths: Optional[List[str]] = None,
        **kwargs
    ):
        """
        Initialize the Operator Scheduling evaluator.
        
        Args:
            timeout_seconds: Maximum time for evaluation
            n_instance: Number of instances to use (None = all)
            data_dir: Directory containing JSON files
            file_paths: List of file paths (from HuggingFace dataset)
        """
        super().__init__(
            template_program=template_program,
            task_description=task_description,
            use_numba_accelerate=False,
            timeout_seconds=timeout_seconds
        )

        self.n_instance = n_instance
        
        # Load instances
        getData = GetData(
            data_dir=data_dir,
            file_paths=file_paths,
            max_instances=n_instance
        )
        self._datasets = getData.generate_instances()
        
        if len(self._datasets) == 0:
            raise ValueError("No valid instances found. Please provide data_dir or file_paths.")
        
        print(f"Loaded {len(self._datasets)} operator scheduling instances")

    def evaluate_program(self, program_str: str, callable_func: callable) -> Any | None:
        """
        Evaluate a priority function for operator scheduling.
        
        Args:
            program_str: The program string (not used directly)
            callable_func: The compute_operation_priority function to evaluate
            
        Returns:
            numpy array of [-avg_latency, -avg_runtime] or None if failed
        """
        return self.evaluate(callable_func)

    def evaluate(self, priority_func: callable) -> Optional[np.ndarray]:
        """
        Evaluate the priority function on all instances.
        
        Args:
            priority_func: Function that computes operation priority
                signature: compute_operation_priority(op_features: dict, schedule_state: dict) -> float
                
        Returns:
            numpy array of [-avg_latency, -avg_runtime] (negated for maximization)
            Returns None if evaluation fails
        """
        total_latency = 0
        total_eval_time = 0.0
        num_evaluated = 0
        num_failed = 0
        
        for instance_name, problem in self._datasets:
            try:
                # Create a copy of the problem to avoid modifying the original
                problem_copy = self._copy_problem(problem)
                
                # Time the scheduling
                start_time = time.time()
                
                # Run list scheduling with the priority function
                schedule = list_schedule(problem_copy, priority_func)
                
                eval_time = time.time() - start_time
                total_eval_time += eval_time
                
                # Verify the schedule
                is_valid, error_msg = verify_schedule(problem_copy, schedule)
                
                if not is_valid:
                    # Invalid schedule - add large penalty
                    total_latency += 1e6
                    num_failed += 1
                else:
                    # Calculate latency
                    latency = evaluate_schedule(problem_copy, schedule)
                    total_latency += latency
                
                num_evaluated += 1
                
            except Exception as e:
                print(f"Error evaluating instance {instance_name}: {e}")
                return None
        
        if num_evaluated == 0:
            return None
        
        avg_latency = total_latency / num_evaluated
        avg_runtime = total_eval_time / num_evaluated
        
        # Return negated values (framework expects maximization)
        # Lower latency is better, lower runtime is better
        return np.array([-avg_latency, -avg_runtime])
    
    def _copy_problem(self, problem: SchedulingProblem) -> SchedulingProblem:
        """Create a deep copy of the problem."""
        from .data_structures import Operation
        
        new_ops = {}
        for op_id, op in problem.operations.items():
            new_op = Operation(
                id=op.id,
                resource=op.resource,
                delay=op.delay,
                predecessors=op.predecessors.copy(),
                successors=op.successors.copy(),
                start_time=-1,
                asap=0,
                alap=float('inf'),
                in_degree=len(op.predecessors)
            )
            new_ops[op_id] = new_op
        
        return SchedulingProblem(
            name=problem.name,
            operations=new_ops,
            delays=problem.delays.copy(),
            resources=problem.resources.copy()
        )
    
    def evaluate_single_instance(
        self,
        priority_func: callable,
        instance_idx: int = 0
    ) -> Optional[Tuple[int, float, dict]]:
        """
        Evaluate on a single instance (useful for debugging).
        
        Args:
            priority_func: The priority function to evaluate
            instance_idx: Index of the instance to evaluate
            
        Returns:
            Tuple of (latency, runtime, info_dict) or None if failed
        """
        if instance_idx >= len(self._datasets):
            print(f"Instance index {instance_idx} out of range")
            return None
        
        instance_name, problem = self._datasets[instance_idx]
        
        try:
            problem_copy = self._copy_problem(problem)
            
            start_time = time.time()
            schedule = list_schedule(problem_copy, priority_func)
            eval_time = time.time() - start_time
            
            is_valid, error_msg = verify_schedule(problem_copy, schedule)
            latency = evaluate_schedule(problem_copy, schedule)
            
            info = {
                'instance_name': instance_name,
                'num_operations': problem.num_operations(),
                'is_valid': is_valid,
                'error_msg': error_msg,
                'schedule': dict(schedule.start_times)
            }
            
            return latency, eval_time, info
            
        except Exception as e:
            print(f"Error: {e}")
            return None


# Convenience function for direct evaluation
def evaluate_priority_function(
    priority_func: callable,
    data_dir: Optional[str] = None,
    file_paths: Optional[List[str]] = None,
    n_instance: Optional[int] = None,
    timeout_seconds: int = 60
) -> Optional[np.ndarray]:
    """
    Convenience function to evaluate a priority function.
    
    Args:
        priority_func: The compute_operation_priority function
        data_dir: Directory with JSON files
        file_paths: List of file paths
        n_instance: Number of instances to evaluate
        timeout_seconds: Timeout for evaluation
        
    Returns:
        numpy array of [-avg_latency, -avg_runtime] or None
    """
    evaluator = OperatorSchedulingEvaluation(
        timeout_seconds=timeout_seconds,
        n_instance=n_instance,
        data_dir=data_dir,
        file_paths=file_paths
    )
    return evaluator.evaluate(priority_func)


if __name__ == '__main__':
    import sys
    
    # Example priority function
    def compute_operation_priority(op_features: dict, schedule_state: dict) -> float:
        """
        Example: Prioritize by ALAP (critical operations first) and height.
        """
        alap = op_features['alap']
        height = op_features['height']
        mobility = op_features['mobility']
        
        # Lower ALAP = more critical = higher priority
        # Higher height = more successors depend on it = higher priority
        # Lower mobility = less flexibility = higher priority
        priority = -alap + height * 10 - mobility
        
        return priority
    
    # Test with a data directory if provided
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
        
        print(f"Testing with data from: {data_dir}")
        
        evaluator = OperatorSchedulingEvaluation(
            data_dir=data_dir,
            timeout_seconds=60
        )
        
        # Test single instance
        result = evaluator.evaluate_single_instance(compute_operation_priority, 0)
        if result:
            latency, runtime, info = result
            print(f"\nSingle instance result:")
            print(f"  Instance: {info['instance_name']}")
            print(f"  Num operations: {info['num_operations']}")
            print(f"  Valid: {info['is_valid']}")
            print(f"  Latency: {latency}")
            print(f"  Runtime: {runtime:.4f}s")
        
        # Full evaluation
        result = evaluator.evaluate(compute_operation_priority)
        if result is not None:
            print(f"\nFull evaluation result:")
            print(f"  Negated avg latency: {result[0]:.4f}")
            print(f"  Negated avg runtime: {result[1]:.4f}")
    else:
        print("Usage: python evaluation.py <data_directory>")
        print("No data directory provided, skipping test.")