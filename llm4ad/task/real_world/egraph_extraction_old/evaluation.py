# Module Name: EGraphExtractionEvaluation
# Last Revision: 2025/12/24
# Description: Evaluates constructive heuristic for E-Graph Extraction Problem.
#              Given an e-graph, build extraction by selecting nodes step-by-step.
#              This module is compatible with the LLM4AD framework.

from __future__ import annotations
import time
from pathlib import Path
from typing import Any, List, Set, Dict
from collections import deque
import numpy as np
from llm4ad.base import Evaluation
from .get_instance import GetData, Instance, ENode
from .template import template_program, task_description

_DATA_DIR = Path(__file__).resolve().parent / "data"

__all__ = ['EGraphExtractionEvaluation']


class EGraphExtractionEvaluation(Evaluation):
    """Evaluator for e-graph extraction problem with constructive approach."""
    
    def __init__(self,
                 instance_files: List[str] | str = None,
                 timeout_seconds: int = 60,
                 **kwargs):
        """
        Args:
            instance_files: Path(s) to JSON instance file(s). If None, uses default.
            timeout_seconds: Maximum time allowed for evaluation.
        """
        super().__init__(
            template_program=template_program,
            task_description=task_description,
            use_numba_accelerate=False,
            timeout_seconds=timeout_seconds
        )
        
        # Use default instance if none provided
        if instance_files is None:
            instance_files = [
                # str(_DATA_DIR / "demo/cycle_test.json"),
                # str(_DATA_DIR / "demo/test1.json"),
                # str(_DATA_DIR / "eval/chess.json"),
                # str(_DATA_DIR / "eval/03d369d0-bb23-477a-8ea1-a452efc850fe.json"),
                str(_DATA_DIR / "eval/resnet50.json"),
                # str(_DATA_DIR / "eval/bert.json"),
            ]
        
        getData = GetData(instance_files)
        self._instances = getData.generate_instances()
    
    def evaluate_program(self, program_str: str, callable_func: callable) -> Any | None:
        """Evaluate the provided function."""
        return self.evaluate(callable_func)
    
    def _has_cycle(self, selected: Dict[str, str], instance: Instance) -> bool:
        """
        Check if selected nodes form a cycle.
        selected: eclass_id -> node_id mapping
        """
        # Build adjacency list from selected nodes
        adj: Dict[str, List[str]] = {}
        for eclass_id, node_id in selected.items():
            node = instance.nodes[node_id]
            # Map to selected nodes in child e-classes
            children = []
            for child_eclass in node.children:
                if child_eclass in selected:
                    children.append(selected[child_eclass])
            adj[node_id] = children
        
        # DFS cycle detection
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {node_id: WHITE for node_id in selected.values()}
        
        def dfs(u: str) -> bool:
            color[u] = GRAY
            for v in adj.get(u, []):
                if color.get(v, WHITE) == GRAY:
                    return True  # Back edge = cycle
                if color.get(v, WHITE) == WHITE and dfs(v):
                    return True
            color[u] = BLACK
            return False
        
        # Check all nodes
        for node_id in selected.values():
            if color[node_id] == WHITE:
                if dfs(node_id):
                    return True
        
        return False
    
    def _get_node_features(self, node_ids: List[str], instance: Instance) -> np.ndarray:
        """Compute feature matrix for candidate nodes."""
        features = []
        for node_id in node_ids:
            node = instance.nodes[node_id]
            features.append([
                node.cost,
                len(node.children),
                hash(node.eclass) % 10000
            ])
        return np.array(features)
    
    def _compute_cost(self, selected: Dict[str, str], instance: Instance) -> float:
        """Compute total cost of selected nodes."""
        return sum(instance.nodes[node_id].cost for node_id in selected.values())
    
    def evaluate(self, select_node_from_eclass: callable) -> np.ndarray | None:
        """
        Evaluate the constructive heuristic across all instances.
        
        Args:
            select_node_from_eclass: Function that selects node from e-class
        
        Returns:
            Array of [-average_cost, -average_runtime] for maximization
            (original problem minimizes cost, so we negate it)
        """
        total_cost = 0.0
        total_eval_time = 0.0
        n_instances = len(self._instances)
        
        for inst_idx, instance in enumerate(self._instances):
            start_time = time.time()
            
            # Initialize selection state
            selected: Dict[str, str] = {}  # eclass_id -> node_id
            pending: deque[str] = deque(instance.root_eclasses)
            visited_eclasses: Set[str] = set()
            
            # Create node_id mapping for all nodes
            node_id_map = {i: nid for i, nid in enumerate(instance.node_ids)}
            
            max_iterations = len(instance.nodes) * 2  # Safety limit
            iteration = 0
            
            while pending and iteration < max_iterations:
                iteration += 1
                
                # Get next e-class to select from
                current_eclass = pending.popleft()
                
                # Skip if already selected
                if current_eclass in selected:
                    continue
                
                # Mark as visited
                visited_eclasses.add(current_eclass)
                
                # Get candidate nodes for this e-class
                if current_eclass not in instance.eclass_to_nodes:
                    print(f"Warning: E-class {current_eclass} has no nodes")
                    continue
                
                candidate_node_ids = instance.eclass_to_nodes[current_eclass]
                
                # Create candidate indices array
                candidate_indices = np.array([
                    instance.node_ids.index(nid) for nid in candidate_node_ids
                ], dtype=int)
                
                # Get features for all nodes (not just candidates)
                all_node_features = self._get_node_features(instance.node_ids, instance)
                
                # Prepare selected_nodes list
                selected_nodes = list(selected.values())
                
                # Prepare pending list
                pending_list = list(pending)
                
                try:
                    # Call user's function
                    decision = select_node_from_eclass(
                        selected_nodes,
                        pending_list,
                        current_eclass,
                        candidate_indices,
                        all_node_features,
                        node_id_map
                    )
                    
                    if not isinstance(decision, (int, np.integer)):
                        print(f"Invalid return type: {type(decision)}")
                        return None
                    
                    decision = int(decision)
                    
                    # Validate decision
                    if decision < 0 or decision >= len(candidate_indices):
                        print(f"Invalid decision {decision}, must be in [0, {len(candidate_indices)})")
                        return None
                    
                    # Select the node
                    selected_node_id = candidate_node_ids[decision]
                    selected[current_eclass] = selected_node_id
                    
                    # Add child e-classes to pending queue
                    node = instance.nodes[selected_node_id]
                    for child_eclass in node.children:
                        if child_eclass not in visited_eclasses:
                            pending.append(child_eclass)
                
                except Exception as e:
                    print(f"Error calling select_node_from_eclass: {e}")
                    import traceback
                    traceback.print_exc()
                    return None
            
            # Verify all necessary e-classes are selected
            # BFS from roots to check coverage
            required_eclasses = set()
            to_visit = deque(instance.root_eclasses)
            while to_visit:
                ec = to_visit.popleft()
                if ec in required_eclasses:
                    continue
                required_eclasses.add(ec)
                
                if ec in selected:
                    node = instance.nodes[selected[ec]]
                    for child_ec in node.children:
                        to_visit.append(child_ec)
            
            # Check if all required e-classes have selections
            missing = required_eclasses - set(selected.keys())
            if missing:
                print(f"Missing selections for e-classes: {missing}")
                return None
            
            # Check for cycles in final selection
            if self._has_cycle(selected, instance):
                print("Cycle detected in final selection")
                return None
            
            # Verify root constraint
            for root_ec in instance.root_eclasses:
                if root_ec not in selected:
                    print(f"Root e-class {root_ec} not selected")
                    return None
            
            # Calculate cost
            inst_cost = self._compute_cost(selected, instance)
            
            eval_time = time.time() - start_time
            total_cost += inst_cost
            total_eval_time += eval_time
        
        avg_cost = total_cost / n_instances
        avg_time = total_eval_time / n_instances
        
        # Return negative values for MAXIMIZATION
        # (original problem minimizes cost, so negate it)
        return np.array([-avg_cost, -avg_time])


if __name__ == '__main__':
    """Test the evaluation."""
    def simple_greedy(selected_nodes, pending_eclasses, current_eclass, 
                      candidate_nodes, node_features, node_id_map):
        """Simple greedy: pick minimum cost node."""
        if len(candidate_nodes) == 0:
            return 0
        
        # Get costs for candidates
        min_idx = 0
        min_cost = node_features[candidate_nodes[0]][0]
        for i in range(1, len(candidate_nodes)):
            cost = node_features[candidate_nodes[i]][0]
            if cost < min_cost:
                min_cost = cost
                min_idx = i
        
        return min_idx
    
    # Test with a sample instance
    evaluator = EGraphExtractionEvaluation(
        instance_files=["data/demo/chess.json"],
        timeout_seconds=60
    )
    result = evaluator.evaluate_program('_', simple_greedy)
    print(f"Result: {result}")
    if result is not None:
        print(f"Negative Cost: {result[0]:.4f} (lower is better)")
        print(f"Negative Runtime: {result[1]:.4f}")