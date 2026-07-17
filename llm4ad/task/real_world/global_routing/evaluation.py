# Module Name: GlobalRoutingEvaluation
# Last Revision: 2025
# Description: Evaluates heuristic algorithms for Global Routing in VLSI circuits.
#              Given a set of nets on a 3D routing grid, the goal is to find
#              routing paths that minimize total cost (wirelength + vias + overflow).
#              This module is designed for the LLM4AD framework.
#
# Parameters:
#    - timeout_seconds: Maximum allowed time (in seconds) for the evaluation process: int (default: 300).
#    - n_instance: Number of problem instances to evaluate: int (default: None = all).
#    - data_dir: Directory containing .cap and .net files: str (default: None).
#    - file_paths: List of file paths from HuggingFace dataset: List[str] (default: None).
#    - congestion_weight: Weight for congestion penalty in routing: float (default: 1.0).
#
# References:
#   - Global Routing problem from HeuriGen benchmark
#   - Based on LLM4AD framework (https://github.com/Optima-CityU/llm4ad)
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
from .router import route_all_nets, compute_net_features, MazeRouter
from .cost_calculator import calculate_routing_cost, count_open_nets
from .data_structures import GridGraph, Net

__all__ = ['GlobalRoutingEvaluation']


class GlobalRoutingEvaluation(Evaluation):
    """Evaluator for Global Routing problem."""

    def __init__(
        self,
        timeout_seconds: int = 300,
        n_instance: Optional[int] = None,
        data_dir: Optional[str] = None,
        file_paths: Optional[List[str]] = None,
        congestion_weight: float = 1.0,
        **kwargs
    ):
        """
        Initialize the Global Routing evaluator.
        
        Args:
            timeout_seconds: Maximum time for evaluation
            n_instance: Number of instances to use (None = all)
            data_dir: Directory containing .cap and .net files
            file_paths: List of file paths (from HuggingFace dataset)
            congestion_weight: Weight for congestion penalty during routing
        """
        super().__init__(
            template_program=template_program,
            task_description=task_description,
            use_numba_accelerate=False,
            timeout_seconds=timeout_seconds
        )

        self.n_instance = n_instance
        self.congestion_weight = congestion_weight
        
        # Load instances
        getData = GetData(
            data_dir=data_dir,
            file_paths=file_paths,
            max_instances=n_instance
        )
        self._datasets = getData.generate_instances()
        
        if len(self._datasets) == 0:
            raise ValueError("No valid instances found. Please provide data_dir or file_paths.")
        
        print(f"Loaded {len(self._datasets)} global routing instances")

    def evaluate_program(self, program_str: str, callable_func: callable) -> Any | None:
        """
        Evaluate a priority function for global routing.
        
        Args:
            program_str: The program string (not used directly)
            callable_func: The compute_net_priority function to evaluate
            
        Returns:
            numpy array of [-total_cost, -avg_runtime] or None if failed
        """
        return self.evaluate(callable_func)

    def evaluate(self, priority_func: callable) -> Optional[np.ndarray]:
        """
        Evaluate the priority function on all instances.
        
        Args:
            priority_func: Function that computes net priority
                signature: compute_net_priority(net_features: dict, congestion_map: np.ndarray) -> float
                
        Returns:
            numpy array of [-total_cost, -avg_runtime] (negated for maximization)
            Returns None if evaluation fails
        """
        total_cost = 0.0
        total_eval_time = 0.0
        num_evaluated = 0
        total_open_nets = 0
        
        for instance_name, grid, nets in self._datasets:
            try:
                # Reset grid demand for this instance
                grid_copy = self._copy_grid(grid)
                grid_copy.init_demand()
                
                # Time the routing
                start_time = time.time()
                
                # Route all nets using the priority function
                solution, num_failed = route_all_nets(
                    grid_copy,
                    nets,
                    priority_func,
                    self.congestion_weight
                )
                
                eval_time = time.time() - start_time
                total_eval_time += eval_time
                
                # Calculate cost
                cost, breakdown = calculate_routing_cost(grid_copy, solution)
                
                # Count open nets
                open_nets = count_open_nets(nets, solution, grid_copy)
                total_open_nets += open_nets
                
                # Add penalty for open nets
                if open_nets > 0:
                    cost += open_nets * 1e6  # Large penalty for unrouted nets
                
                total_cost += cost
                num_evaluated += 1
                
            except Exception as e:
                print(f"Error evaluating instance {instance_name}: {e}")
                return None
        
        if num_evaluated == 0:
            return None
        
        avg_cost = total_cost / num_evaluated
        avg_runtime = total_eval_time / num_evaluated
        
        # Return negated values (framework expects maximization)
        return np.array([-avg_cost, -avg_runtime])
    
    def _copy_grid(self, grid: GridGraph) -> GridGraph:
        """Create a copy of the grid for evaluation."""
        grid_copy = GridGraph(
            num_layers=grid.num_layers,
            num_gridx=grid.num_gridx,
            num_gridy=grid.num_gridy,
            unit_length_cost=grid.unit_length_cost,
            unit_via_cost=grid.unit_via_cost,
            overflow_weights=grid.overflow_weights.copy(),
            x_coords=grid.x_coords.copy(),
            y_coords=grid.y_coords.copy()
        )
        
        # Copy layer information
        for layer in grid.layers:
            from .data_structures import LayerInfo
            layer_copy = LayerInfo(
                name=layer.name,
                direction=layer.direction,
                min_length=layer.min_length,
                capacity=layer.capacity.copy()
            )
            grid_copy.layers.append(layer_copy)
        
        return grid_copy
    
    def evaluate_single_instance(
        self,
        priority_func: callable,
        instance_idx: int = 0
    ) -> Optional[Tuple[float, float, dict]]:
        """
        Evaluate on a single instance (useful for debugging).
        
        Args:
            priority_func: The priority function to evaluate
            instance_idx: Index of the instance to evaluate
            
        Returns:
            Tuple of (cost, runtime, cost_breakdown) or None if failed
        """
        if instance_idx >= len(self._datasets):
            print(f"Instance index {instance_idx} out of range")
            return None
        
        instance_name, grid, nets = self._datasets[instance_idx]
        
        try:
            grid_copy = self._copy_grid(grid)
            grid_copy.init_demand()
            
            start_time = time.time()
            solution, num_failed = route_all_nets(
                grid_copy,
                nets,
                priority_func,
                self.congestion_weight
            )
            eval_time = time.time() - start_time
            
            cost, breakdown = calculate_routing_cost(grid_copy, solution)
            open_nets = count_open_nets(nets, solution, grid_copy)
            
            breakdown['open_nets'] = open_nets
            breakdown['num_failed'] = num_failed
            breakdown['instance_name'] = instance_name
            breakdown['num_nets'] = len(nets)
            
            return cost, eval_time, breakdown
            
        except Exception as e:
            print(f"Error: {e}")
            return None


# For convenience, also support direct evaluation without the class
def evaluate_priority_function(
    priority_func: callable,
    data_dir: Optional[str] = None,
    file_paths: Optional[List[str]] = None,
    n_instance: Optional[int] = None,
    timeout_seconds: int = 300,
    congestion_weight: float = 1.0
) -> Optional[np.ndarray]:
    """
    Convenience function to evaluate a priority function.
    
    Args:
        priority_func: The compute_net_priority function
        data_dir: Directory with .cap and .net files
        file_paths: List of file paths
        n_instance: Number of instances to evaluate
        timeout_seconds: Timeout for evaluation
        congestion_weight: Weight for congestion penalty
        
    Returns:
        numpy array of [-total_cost, -avg_runtime] or None
    """
    evaluator = GlobalRoutingEvaluation(
        timeout_seconds=timeout_seconds,
        n_instance=n_instance,
        data_dir=data_dir,
        file_paths=file_paths,
        congestion_weight=congestion_weight
    )
    return evaluator.evaluate(priority_func)


if __name__ == '__main__':
    import sys
    
    # Example priority function
    def compute_net_priority(net_features: dict, congestion_map: np.ndarray) -> float:
        """
        Example: Prioritize smaller nets with more pins.
        """
        hpwl = net_features['hpwl']
        num_pins = net_features['num_pins']
        
        # Smaller HPWL = higher priority, more pins = higher priority
        priority = -hpwl + num_pins * 10
        
        return priority
    
    # Test with a data directory if provided
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
        
        print(f"Testing with data from: {data_dir}")
        
        evaluator = GlobalRoutingEvaluation(
            data_dir=data_dir,
            timeout_seconds=300,
            congestion_weight=1.0
        )
        
        # Test single instance
        result = evaluator.evaluate_single_instance(compute_net_priority, 0)
        if result:
            cost, runtime, breakdown = result
            print(f"\nSingle instance result:")
            print(f"  Cost: {cost:.4f}")
            print(f"  Runtime: {runtime:.4f}s")
            print(f"  Breakdown: {breakdown}")
        
        # Full evaluation
        result = evaluator.evaluate(compute_net_priority)
        if result is not None:
            print(f"\nFull evaluation result:")
            print(f"  Negated cost: {result[0]:.4f}")
            print(f"  Negated runtime: {result[1]:.4f}")
    else:
        print("Usage: python evaluation.py <data_directory>")
        print("No data directory provided, skipping test.")
