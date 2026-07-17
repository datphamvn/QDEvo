# Module Name: EGraphExtractionEvaluation
# Description: Evaluates constructive heuristics for E-Graph Extraction problem.
#              Given an e-graph with nodes and e-classes, the goal is to extract
#              an optimal expression tree that minimizes total cost while satisfying
#              structural constraints (root selection, child selection, acyclicity).
#
# Parameters:
#    - timeout_seconds: Maximum allowed time for evaluation: int (default: 30)
#    - data_path: Path to data folder: str (default: 'data/egraph_extraction')
#    - split: Which data split to use: str (default: 'demo')

from __future__ import annotations
import time
from typing import Any, Dict, List, Set, Tuple
from collections import defaultdict
import numpy as np

from llm4ad.base import Evaluation
from .get_instance import GetData, build_graph_structures
from .template import template_program, task_description

__all__ = ['EGraphExtractionEvaluation']


class EGraphExtractionEvaluation(Evaluation):
    """Evaluator for E-Graph Extraction problem using constructive heuristics."""
    
    def __init__(self,
                 timeout_seconds: int = 30,
                 data_path: str = 'data/egraph_extraction',
                 split: str = 'demo',
                 instance_names: list = None,
                 **kwargs):
        """
        Initialize the E-Graph Extraction evaluator.
        
        Args:
            timeout_seconds: Maximum time allowed for evaluation
            data_path: Path to the data folder containing e-graph instances
            split: Which split to use ('demo' for training, 'eval' for testing)
            instance_names: List of specific instance names to evaluate (without .json extension).
                           If None, all instances in the split are used.
                           Examples: ['cycle_test', 'test1'] or ['bert', 'chess']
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
            # Warn if some requested instances not found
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
    
    def construct_solution(self,
                          nodes: Dict[str, dict],
                          root_eclasses: List[str],
                          eclass_to_nodes: Dict[str, List[str]],
                          node_to_child_eclasses: Dict[str, Set[str]],
                          heuristic: callable) -> List[str] | None:
        """
        Construct a solution using the heuristic function in a top-down manner.
        
        Args:
            nodes: Dictionary of node_id -> node_info
            root_eclasses: List of root e-class IDs
            eclass_to_nodes: Map from e-class ID to list of node IDs
            node_to_child_eclasses: Map from node ID to set of child e-class IDs
            heuristic: The heuristic function to select nodes
            
        Returns:
            List of selected node IDs, or None if construction fails
        """
        selected: Dict[str, str] = {}  # eclass_id -> selected_node_id
        
        # Prepare graph info for the heuristic
        graph_info = {
            'eclass_to_nodes': eclass_to_nodes,
            'node_costs': {nid: nodes[nid]['cost'] for nid in nodes},
            'node_to_child_eclasses': {nid: list(ecs) for nid, ecs in node_to_child_eclasses.items()},
            'root_eclasses': root_eclasses
        }
        
        def process_eclass(eclass_id: str, path: Set[str]) -> bool:
            """
            Process an e-class: select a node and recursively process children.
            
            Args:
                eclass_id: The e-class to process
                path: Set of e-class IDs in the current path (for cycle detection)
                
            Returns:
                True if successful, False if a cycle or error occurred
            """
            # Already processed this e-class
            if eclass_id in selected:
                return True
            
            # Cycle detected - this e-class is in our current path
            if eclass_id in path:
                return False
            
            # Get candidate nodes for this e-class
            candidate_node_ids = eclass_to_nodes.get(eclass_id, [])
            if not candidate_node_ids:
                return False  # No nodes available
            
            # Build candidate info list (sorted for determinism)
            candidates = []
            for node_id in sorted(candidate_node_ids):
                node_info = nodes[node_id]
                child_ecs = node_to_child_eclasses.get(node_id, set())
                
                # Check if this node would create an immediate cycle
                creates_cycle = any(ec in path for ec in child_ecs)
                
                # Skip nodes that would create cycles
                if creates_cycle:
                    continue
                
                candidates.append({
                    'id': node_id,
                    'cost': node_info['cost'],
                    'op': node_info.get('op', ''),
                    'child_eclasses': list(child_ecs),
                    'num_children': len(child_ecs)
                })
            
            # If all candidates create cycles, we can't proceed
            if not candidates:
                return False
            
            # Call the heuristic to select a node
            try:
                chosen_id = heuristic(
                    eclass_id,
                    candidates,
                    list(selected.values()),
                    graph_info
                )
            except Exception:
                return False
            
            # Validate the choice
            if chosen_id not in candidate_node_ids:
                return False
            
            # Record the selection
            selected[eclass_id] = chosen_id
            
            # Add current e-class to path for child processing
            new_path = path | {eclass_id}
            
            # Recursively process child e-classes (sorted for determinism)
            child_eclasses = node_to_child_eclasses.get(chosen_id, set())
            for child_ec in sorted(child_eclasses):
                if not process_eclass(child_ec, new_path):
                    return False
            
            return True
        
        # Process each root e-class
        for root_ec in root_eclasses:
            if not process_eclass(root_ec, set()):
                return None
        
        return list(selected.values())
    
    def verify_solution(self,
                       nodes: Dict[str, dict],
                       root_eclasses: List[str],
                       selected_nodes: List[str],
                       eclass_to_nodes: Dict[str, List[str]],
                       node_to_child_eclasses: Dict[str, Set[str]]) -> Tuple[bool, str]:
        """
        Verify that a solution satisfies all constraints.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        selected_set = set(selected_nodes)
        
        # Check for unknown nodes
        unknown = [n for n in selected_set if n not in nodes]
        if unknown:
            return False, f"Unknown nodes selected: {unknown}"
        
        # Build selected_by_eclass mapping
        selected_by_ec: Dict[str, List[str]] = defaultdict(list)
        for nid in selected_set:
            if nid in nodes:
                selected_by_ec[nodes[nid]['eclass']].append(nid)
        
        # 1. Root selection: each root e-class has exactly 1 selected node
        for ec in root_eclasses:
            cnt = len(selected_by_ec.get(ec, []))
            if cnt != 1:
                return False, f"Root e-class '{ec}' has {cnt} selected nodes (expected 1)"
        
        # 2. Child selection: for each selected node, each child e-class has exactly 1 selected
        for nid in selected_set:
            if nid not in nodes:
                continue
            child_ecs = node_to_child_eclasses.get(nid, set())
            for child_ec in child_ecs:
                cnt = len(selected_by_ec.get(child_ec, []))
                if cnt != 1:
                    return False, f"Node '{nid}': child e-class '{child_ec}' has {cnt} selected (expected 1)"
        
        # 3. Acyclicity: check for cycles in selected subgraph
        adj: Dict[str, List[str]] = defaultdict(list)
        for nid in selected_set:
            if nid not in nodes:
                continue
            for child_ec in node_to_child_eclasses.get(nid, set()):
                child_list = selected_by_ec.get(child_ec, [])
                if child_list:
                    adj[nid].append(child_list[0])
        
        # DFS for cycle detection
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {n: WHITE for n in selected_set}
        
        def has_cycle_from(u: str) -> bool:
            color[u] = GRAY
            for v in adj.get(u, []):
                if color[v] == GRAY:
                    return True
                if color[v] == WHITE and has_cycle_from(v):
                    return True
            color[u] = BLACK
            return False
        
        for n in selected_set:
            if color[n] == WHITE:
                if has_cycle_from(n):
                    return False, "Selected subgraph contains cycles"
        
        return True, ""
    
    def calculate_cost(self, nodes: Dict[str, dict], selected_nodes: List[str]) -> float:
        """Calculate the total cost of selected nodes."""
        return sum(nodes[n]['cost'] for n in selected_nodes if n in nodes)
    
    def evaluate(self, heuristic: callable) -> np.ndarray | None:
        """
        Evaluate the heuristic function on all instances.
        
        Args:
            heuristic: The select_node heuristic function
            
        Returns:
            numpy array of [-average_cost, -average_runtime] or None if evaluation fails
        """
        total_cost = 0.0
        total_time = 0.0
        n_valid = 0
        
        for instance_name, (nodes, root_eclasses) in self._datasets.items():
            # Build graph structures
            eclass_to_nodes, node_to_child_eclasses = build_graph_structures(nodes)
            
            # Measure construction time
            start_time = time.time()
            
            # Construct solution using the heuristic
            solution = self.construct_solution(
                nodes,
                root_eclasses,
                eclass_to_nodes,
                node_to_child_eclasses,
                heuristic
            )
            
            elapsed = time.time() - start_time
            
            # Check if construction succeeded
            if solution is None:
                # Heuristic failed to construct a valid solution
                return None
            
            # Verify the solution
            is_valid, error_msg = self.verify_solution(
                nodes,
                root_eclasses,
                solution,
                eclass_to_nodes,
                node_to_child_eclasses
            )
            
            if not is_valid:
                # Solution doesn't satisfy constraints
                return None
            
            # Calculate cost
            cost = self.calculate_cost(nodes, solution)
            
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
    import sys
    
    def select_node(eclass_id: str, 
                    candidate_nodes: list, 
                    selected_nodes: list,
                    graph_info: dict) -> str:
        """Simple greedy heuristic: select minimum cost node."""
        min_cost = float('inf')
        selected_id = candidate_nodes[0]['id']
        
        for node in candidate_nodes:
            if node['cost'] < min_cost:
                min_cost = node['cost']
                selected_id = node['id']
        
        return selected_id
    
    try:
        evaluator = EGraphExtractionEvaluation(
            data_path='data/egraph_extraction',
            split='demo'
        )
        result = evaluator.evaluate_program('_', select_node)
        if result is not None:
            print(f"Evaluation result: cost={-result[0]:.4f}, time={-result[1]:.6f}s")
        else:
            print("Evaluation failed")
    except FileNotFoundError as e:
        print(f"Data not found: {e}")
        print("Please download the data from HuggingFace first.")