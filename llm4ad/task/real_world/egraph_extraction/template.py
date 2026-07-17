template_program = '''
import numpy as np
from typing import List, Dict, Set

def select_node(eclass_id: str, 
                candidate_nodes: List[Dict], 
                selected_nodes: List[str],
                graph_info: Dict) -> str:
    """
    Design a novel algorithm to select which node to extract from an e-class.
    
    This function is called during a top-down traversal of the e-graph, starting from root e-classes.
    For each e-class that needs a node selected, this function chooses one node from the candidates.
    The selected node's child e-classes will then be processed recursively.
    
    Args:
        eclass_id: ID of the current e-class to select a node from.
        candidate_nodes: List of candidate node dictionaries, each containing:
            - 'id': Node ID (string)
            - 'cost': Cost of this node (float)
            - 'op': Operation/label of this node (string)
            - 'child_eclasses': List of child e-class IDs that this node depends on
            - 'num_children': Number of child e-classes
        selected_nodes: List of node IDs that have already been selected in this extraction.
        graph_info: Dictionary containing additional graph information:
            - 'eclass_to_nodes': Dict mapping e-class ID to list of node IDs in that e-class
            - 'node_costs': Dict mapping node ID to its cost
            - 'node_to_child_eclasses': Dict mapping node ID to list of its child e-class IDs
            - 'root_eclasses': List of root e-class IDs
    
    Returns:
        The ID of the selected node (must be one of the candidate node IDs).
    
    Note:
        - Lower cost is better (minimization objective)
        - The solution must be acyclic
        - Candidates that would create immediate cycles are already filtered out
    """
    # Simple greedy: select the node with minimum cost
    min_cost = float('inf')
    selected_id = candidate_nodes[0]['id']
    
    for node in candidate_nodes:
        if node['cost'] < min_cost:
            min_cost = node['cost']
            selected_id = node['id']
    
    return selected_id
'''

task_description = """Given an e-graph (equivalence graph) data structure used in compiler optimization and term rewriting, \
the goal is to extract an optimal expression tree that minimizes total cost while satisfying structural constraints.

An e-graph contains:
- E-classes: Groups of equivalent expressions (nodes)
- E-nodes: Individual expressions belonging to e-classes, each with a cost and child dependencies

The extraction must satisfy:
1. Root selection: Exactly one node selected from each root e-class
2. Child selection: If a node is selected, exactly one node from each of its child e-classes must also be selected
3. Acyclicity: The selected nodes must form a DAG (no cycles)

The task uses a constructive top-down approach: starting from root e-classes, iteratively select nodes using a heuristic. \
Design a novel algorithm that selects the best node from each e-class to minimize total extraction cost while avoiding cycles."""