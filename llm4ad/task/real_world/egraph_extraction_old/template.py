"""Template for e-graph extraction constructive heuristic."""

template_program = '''
import numpy as np
from typing import List, Set

def select_node_from_eclass(
    selected_nodes: List[str],
    pending_eclasses: List[str],
    current_eclass: str,
    candidate_nodes: np.ndarray,
    node_features: np.ndarray,
    node_id_map: dict
) -> int:
    """
    Design a novel algorithm to select which node to pick from the current e-class.
    
    Args:
        selected_nodes: List of node IDs already selected in this extraction.
        pending_eclasses: List of e-class IDs that still need node selection.
        current_eclass: The e-class ID we're currently selecting from.
        candidate_nodes: Array of indices (into node_id_map) of nodes in current_eclass.
        node_features: 2D array where each row contains features for a candidate node:
                      [cost, num_children, eclass_hash]
        node_id_map: Dictionary mapping index -> node_id string.
    
    Returns:
        Index into candidate_nodes array [0, len(candidate_nodes)-1] to select that node.
        
    Strategy Tips:
        - Minimize cost: Lower cost nodes are generally better
        - Consider children: Nodes with fewer children may lead to simpler solutions
        - Look ahead: Think about what e-classes will become active after selection
        - Balance greedily: Pick cheap nodes, but consider global impact
    """
    # Simple baseline: select the node with minimum cost
    if len(candidate_nodes) == 0:
        return 0
    
    # Get costs for all candidates
    costs = node_features[:, 0]  # First column is cost
    
    # Return index of minimum cost candidate
    min_idx = 0
    min_cost = costs[candidate_nodes[0]]
    for i in range(1, len(candidate_nodes)):
        if costs[candidate_nodes[i]] < min_cost:
            min_cost = costs[candidate_nodes[i]]
            min_idx = i
    
    return min_idx
'''

task_description = """
The E-Graph Extraction Problem involves selecting nodes from an equality graph (e-graph) to form a valid extraction that minimizes total cost while satisfying structural constraints.

**Problem Details:**
- E-graph represents functionally equivalent expressions compactly
- Each e-class (equivalence class) contains multiple e-nodes (expressions)
- Must select exactly one e-node from each required e-class
- Selection must satisfy:
  1. Root constraint: Select one node from each root e-class
  2. Child constraint: If node selected, select one from each child e-class
  3. Acyclicity: No cycles in selected subgraph
- Objective: Minimize total cost of selected nodes

**Your Task:**
Design a constructive heuristic that builds the extraction step-by-step. The framework will:
1. Start with root e-classes (must select from these)
2. When a node is selected, its child e-classes become active
3. Present you with each active e-class one at a time
4. You decide: which node to select from that e-class

At each step, you see:
- Already selected nodes
- Current e-class to select from
- Candidate nodes (with costs and features)
- Pending e-classes that will need selection

**Key Trade-offs:**
- **Greedy local cost** vs **global optimization**: Cheap node now might force expensive choices later
- **Leaf nodes** vs **nodes with children**: Leaf nodes are simple but might not be optimal
- **Cost vs complexity**: Low-cost nodes might have more children (more subproblems)

**What Makes This Hard:**
- Greedy cost minimization can get stuck in bad configurations
- Must avoid cycles (selecting nodes that reference each other)
- Order of selection matters (early choices constrain later options)
- No backtracking (once selected, can't change)

Help me design a novel algorithm that makes smart node selections to minimize total extraction cost.
"""