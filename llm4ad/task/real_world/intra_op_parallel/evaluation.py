# Module Name: IntraOpParallelEvaluation
# Description: Evaluates constructive heuristics for Intra-Op Parallel problem.
#              Given a computation graph with nodes and strategy choices,
#              select one strategy per node to minimize total cost while
#              respecting memory usage limits at each time point.
#
# Parameters:
#    - timeout_seconds: Maximum allowed time for evaluation: int (default: 30)
#    - data_path: Path to data folder: str (default: 'data/intra_op_parallel')
#    - split: Which data split to use: str (default: 'demo')
#    - instance_names: List of specific instances to evaluate (default: None = all)

from __future__ import annotations
import time
from typing import Any, Dict, List, Tuple, Optional
import numpy as np

from llm4ad.base import Evaluation
from .get_instance import GetData, Problem, Solution, load_problem
from .template import template_program, task_description

__all__ = ['IntraOpParallelEvaluation']


class IntraOpParallelEvaluation(Evaluation):
    """Evaluator for Intra-Op Parallel problem using constructive heuristics."""
    
    def __init__(self,
                 timeout_seconds: int = 30,
                 data_path: str = 'data/intra_op_parallel',
                 split: str = 'demo',
                 instance_names: List[str] = None,
                 **kwargs):
        """
        Initialize the Intra-Op Parallel evaluator.
        
        Args:
            timeout_seconds: Maximum time allowed for evaluation
            data_path: Path to the data folder containing problem instances
            split: Which split to use ('demo' for training, 'eval' for testing)
            instance_names: List of specific instance names to evaluate (without .json).
                           If None, all instances in the split are used.
        """
        super().__init__(
            template_program=template_program,
            task_description=task_description,
            use_numba_accelerate=False,
            timeout_seconds=timeout_seconds
        )
        
        self.data_path = data_path
        self.split = split
        
        # Load instances
        getData = GetData(data_path, split)
        all_instances = getData.load_instances()
        
        # Filter instances if specific names provided
        if instance_names is not None:
            self._datasets = {
                name: data for name, data in all_instances.items() 
                if name in instance_names
            }
            missing = set(instance_names) - set(self._datasets.keys())
            if missing:
                import warnings
                warnings.warn(f"Instances not found: {missing}")
        else:
            self._datasets = all_instances
        
        self.n_instance = len(self._datasets)
    
    def evaluate_program(self, program_str: str, callable_func: callable) -> Any | None:
        """Evaluate a program by calling the evaluate method with the callable."""
        return self.evaluate(callable_func)
    
    def get_processing_order(self, problem: Problem) -> List[int]:
        """
        Get the order to process nodes (topological by interval start time).
        
        Returns list of node indices sorted by (interval_start, interval_end, index).
        """
        order = list(range(len(problem.nodes)))
        order.sort(key=lambda i: (
            problem.nodes[i].interval[0],
            problem.nodes[i].interval[1],
            i
        ))
        return order
    
    def compute_edge_cost(self, 
                          problem: Problem,
                          node_idx: int,
                          strategy_idx: int,
                          selected_strategies: Dict[int, int]) -> int:
        """
        Compute total edge cost from this node/strategy to already-selected nodes.
        
        Args:
            problem: The problem instance
            node_idx: Index of current node
            strategy_idx: Strategy index being considered
            selected_strategies: Dict mapping node_idx -> selected strategy_idx
            
        Returns:
            Sum of edge costs to already-processed neighbors
        """
        node = problem.nodes[node_idx]
        total_edge_cost = 0
        
        for edge in node.edges:
            n0, n1 = edge.nodes
            
            # Determine which node is the neighbor
            if n0 == node_idx:
                neighbor_idx = n1
            else:
                neighbor_idx = n0
            
            # Only count edges to already-selected nodes
            if neighbor_idx not in selected_strategies:
                continue
            
            neighbor_strategy = selected_strategies[neighbor_idx]
            
            # Compute edge strategy index
            # Edge costs are stored as flattened k x l matrix where
            # k = strategies of first node, l = strategies of second node
            # Index = strategy_of_n0 * num_strategies_n1 + strategy_of_n1
            num_strategies_n0 = len(problem.nodes[n0].strategies)
            num_strategies_n1 = len(problem.nodes[n1].strategies)
            
            if n0 == node_idx:
                edge_strategy_idx = strategy_idx * num_strategies_n1 + neighbor_strategy
            else:
                edge_strategy_idx = neighbor_strategy * num_strategies_n1 + strategy_idx
            
            total_edge_cost += edge.strategies[edge_strategy_idx].cost
        
        return total_edge_cost
    
    def check_feasibility(self,
                          problem: Problem,
                          node_idx: int,
                          strategy_idx: int,
                          current_usages: np.ndarray) -> bool:
        """
        Check if selecting this strategy would violate usage limits.
        
        Args:
            problem: The problem instance
            node_idx: Index of current node
            strategy_idx: Strategy index being considered  
            current_usages: Array of current usage at each time point
            
        Returns:
            True if feasible, False if would violate usage limit
        """
        if problem.usage_limit is None:
            return True
        
        node = problem.nodes[node_idx]
        strategy = node.strategies[strategy_idx]
        
        if strategy.usage is None:
            return True
        
        start, end = node.interval
        for t in range(start, end):
            if current_usages[t] + strategy.usage > problem.usage_limit:
                return False
        
        return True
    
    def construct_solution(self,
                          problem: Problem,
                          heuristic: callable) -> Tuple[Optional[List[int]], float]:
        """
        Construct a solution using the heuristic function.
        
        Args:
            problem: The problem instance
            heuristic: The heuristic function to select strategies
            
        Returns:
            Tuple of (solution_strategies or None, construction_time)
        """
        num_nodes = len(problem.nodes)
        max_time = max(node.interval[1] for node in problem.nodes) if problem.nodes else 0
        
        # Initialize tracking
        current_usages = np.zeros(max_time, dtype=np.int64)
        selected_strategies: Dict[int, int] = {}
        solution = [0] * num_nodes
        
        # Get processing order
        processing_order = self.get_processing_order(problem)
        
        start_time = time.time()
        
        for processed_count, node_idx in enumerate(processing_order):
            node = problem.nodes[node_idx]
            
            # Build candidate strategies
            candidates = []
            for strategy_idx, strategy in enumerate(node.strategies):
                node_cost = strategy.cost
                edge_cost = self.compute_edge_cost(problem, node_idx, strategy_idx, selected_strategies)
                is_feasible = self.check_feasibility(problem, node_idx, strategy_idx, current_usages)
                
                candidates.append({
                    'strategy_idx': strategy_idx,
                    'node_cost': node_cost,
                    'edge_cost': edge_cost,
                    'total_cost': node_cost + edge_cost,
                    'usage': strategy.usage if strategy.usage is not None else 0,
                    'is_feasible': is_feasible
                })
            
            # Prepare problem info
            problem_info = {
                'usage_limit': problem.usage_limit,
                'num_nodes': num_nodes,
                'num_processed': processed_count,
                'node_interval': node.interval,
                'selected_strategies': dict(selected_strategies)  # Copy
            }
            
            # Call heuristic
            try:
                chosen_strategy = heuristic(
                    node_idx,
                    candidates,
                    current_usages.copy(),
                    problem_info
                )
            except Exception:
                return None, time.time() - start_time
            
            # Validate choice
            valid_indices = [c['strategy_idx'] for c in candidates]
            if chosen_strategy not in valid_indices:
                return None, time.time() - start_time
            
            # Update state
            solution[node_idx] = chosen_strategy
            selected_strategies[node_idx] = chosen_strategy
            
            # Update usage
            strategy = node.strategies[chosen_strategy]
            if strategy.usage is not None:
                start, end = node.interval
                for t in range(start, end):
                    current_usages[t] += strategy.usage
        
        elapsed = time.time() - start_time
        return solution, elapsed
    
    def verify_solution(self, problem: Problem, solution: List[int]) -> Tuple[bool, str]:
        """
        Verify that a solution satisfies all constraints.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        if len(solution) != len(problem.nodes):
            return False, f"Solution length {len(solution)} != num nodes {len(problem.nodes)}"
        
        # Check strategy indices are valid
        for node_idx, strategy_idx in enumerate(solution):
            node = problem.nodes[node_idx]
            if not (0 <= strategy_idx < len(node.strategies)):
                return False, f"Invalid strategy {strategy_idx} for node {node_idx}"
        
        # Check usage limits
        if problem.usage_limit is not None:
            max_time = max(node.interval[1] for node in problem.nodes)
            total_usages = np.zeros(max_time, dtype=np.int64)
            
            for node_idx, strategy_idx in enumerate(solution):
                node = problem.nodes[node_idx]
                strategy = node.strategies[strategy_idx]
                if strategy.usage is not None:
                    start, end = node.interval
                    for t in range(start, end):
                        total_usages[t] += strategy.usage
            
            for t in range(max_time):
                if total_usages[t] > problem.usage_limit:
                    return False, f"Usage limit exceeded at time {t}: {total_usages[t]} > {problem.usage_limit}"
        
        return True, ""
    
    def calculate_cost(self, problem: Problem, solution: List[int], debug: bool = False) -> int:
        """Calculate the total cost of a solution (node costs + edge costs)."""
        total_node_cost = 0
        total_edge_cost = 0
        
        # Node costs
        for node_idx, strategy_idx in enumerate(solution):
            node = problem.nodes[node_idx]
            if not (0 <= strategy_idx < len(node.strategies)):
                if debug:
                    print(f"ERROR: Invalid strategy_idx {strategy_idx} for node {node_idx} (has {len(node.strategies)} strategies)")
                return float('inf')
            cost = node.strategies[strategy_idx].cost
            total_node_cost += cost
            if debug and cost > 1e15:
                print(f"WARNING: Large node cost {cost} at node {node_idx}")
        
        # Edge costs
        for edge_idx, edge in enumerate(problem.edges):
            n0, n1 = edge.nodes
            s0, s1 = solution[n0], solution[n1]
            num_strategies_n1 = len(problem.nodes[n1].strategies)
            edge_strategy_idx = s0 * num_strategies_n1 + s1
            
            if not (0 <= edge_strategy_idx < len(edge.strategies)):
                if debug:
                    print(f"ERROR: Invalid edge_strategy_idx {edge_strategy_idx} for edge {edge_idx} ({n0}->{n1})")
                    print(f"  s0={s0}, s1={s1}, num_strategies_n1={num_strategies_n1}")
                    print(f"  edge has {len(edge.strategies)} strategies")
                return float('inf')
            
            cost = edge.strategies[edge_strategy_idx].cost
            total_edge_cost += cost
            if debug and cost > 1e15:
                print(f"WARNING: Large edge cost {cost} at edge {edge_idx} ({n0}->{n1})")
        
        if debug:
            print(f"Total: node_cost={total_node_cost}, edge_cost={total_edge_cost}, total={total_node_cost + total_edge_cost}")
        
        return total_node_cost + total_edge_cost
    
    def evaluate(self, heuristic: callable) -> np.ndarray | None:
        """
        Evaluate the heuristic function on all instances.
        
        Args:
            heuristic: The select_strategy heuristic function
            
        Returns:
            numpy array of [-average_cost, -average_runtime] or None if evaluation fails
        """
        total_cost = 0
        total_time = 0.0
        n_valid = 0
        
        for instance_name, problem in self._datasets.items():
            # Construct solution using the heuristic
            solution, elapsed = self.construct_solution(problem, heuristic)
            
            if solution is None:
                # Heuristic failed to construct a solution
                return None
            
            # Verify the solution
            is_valid, error_msg = self.verify_solution(problem, solution)
            
            if not is_valid:
                # Solution doesn't satisfy constraints
                return None
            
            # Calculate cost (enable debug if result seems too large)
            cost = self.calculate_cost(problem, solution, debug=False)
            
            # Debug if cost seems unreasonably large
            if cost > 1e18:
                print(f"DEBUG: Extremely large cost {cost} for instance {instance_name}")
                print(f"  Solution: {solution[:20]}..." if len(solution) > 20 else f"  Solution: {solution}")
                self.calculate_cost(problem, solution, debug=True)
            
            total_cost += cost
            total_time += elapsed
            n_valid += 1
        
        if n_valid == 0:
            return None
        
        avg_cost = total_cost / n_valid
        avg_time = total_time / n_valid
        
        # Return negative values because the framework maximizes
        # but we want to minimize cost and runtime
        return np.array([-avg_cost, -avg_time])


if __name__ == '__main__':
    # Test the evaluator with the default heuristic
    def select_strategy(node_idx: int,
                        candidate_strategies: list,
                        current_usages,
                        problem_info: dict) -> int:
        """Simple greedy: select feasible strategy with minimum total cost."""
        feasible = [s for s in candidate_strategies if s['is_feasible']]
        
        if feasible:
            best = min(feasible, key=lambda s: s['total_cost'])
            return best['strategy_idx']
        else:
            best = min(candidate_strategies, key=lambda s: s['total_cost'])
            return best['strategy_idx']
    
    try:
        evaluator = IntraOpParallelEvaluation(
            data_path='data/intra_op_parallel',
            split='demo'
        )
        result = evaluator.evaluate_program('_', select_strategy)
        if result is not None:
            print(f"Evaluation result: cost={-result[0]:.2f}, time={-result[1]:.6f}s")
        else:
            print("Evaluation failed")
    except FileNotFoundError as e:
        print(f"Data not found: {e}")
        print("Please download the data from HuggingFace first.")