template_program = '''
import numpy as np
from typing import List, Dict

def select_strategy(node_idx: int,
                    candidate_strategies: List[Dict],
                    current_usages: np.ndarray,
                    problem_info: Dict) -> int:
    """
    Design a novel algorithm to select a strategy for a node in ML model sharding.
    
    This function is called during a topological traversal of the computation graph,
    processing nodes in order of their time intervals. For each node, select one
    strategy that balances cost minimization with memory usage constraints.
    
    Args:
        node_idx: Index of the current node being processed.
        candidate_strategies: List of candidate strategy dictionaries, each containing:
            - 'strategy_idx': Index of this strategy (0-based within the node)
            - 'node_cost': Cost of selecting this strategy for the node
            - 'edge_cost': Sum of edge costs to already-processed nodes
            - 'total_cost': node_cost + edge_cost
            - 'usage': Memory usage of this strategy
            - 'is_feasible': Whether selecting this strategy respects usage limit
        current_usages: Array of current memory usage at each time point.
        problem_info: Dictionary containing problem information:
            - 'usage_limit': Maximum allowed usage at any time point
            - 'num_nodes': Total number of nodes
            - 'num_processed': Number of nodes already processed
            - 'node_interval': (start, end) time interval for this node
            - 'selected_strategies': Dict mapping processed node_idx to selected strategy_idx
    
    Returns:
        The strategy_idx of the selected strategy (must be from candidate_strategies
        and should be feasible to ensure a valid solution).
    
    Note:
        - Lower total_cost is better (minimization objective)
        - Only feasible strategies guarantee valid solutions
        - If no feasible strategy exists, the problem may be infeasible from this state
    """
    # Simple greedy: select the feasible strategy with minimum total cost
    feasible = [s for s in candidate_strategies if s['is_feasible']]
    
    if feasible:
        best = min(feasible, key=lambda s: s['total_cost'])
        return best['strategy_idx']
    else:
        # No feasible strategy - select minimum cost anyway (will fail verification)
        best = min(candidate_strategies, key=lambda s: s['total_cost'])
        return best['strategy_idx']
'''

task_description = """Given a computation graph for ML model execution across multiple devices, \
the goal is to select one sharding strategy per node to minimize total cost while respecting memory usage limits.

Each node represents an operation with multiple strategy choices, each having:
- A node cost (computational cost of that strategy)
- A memory usage over a time interval
- Edge costs to neighboring nodes depending on both strategies chosen

Constraints:
- Total memory usage at any time point must not exceed the usage limit
- Each node must have exactly one strategy selected

The task uses a constructive approach: process nodes in topological order (by time interval) and \
select strategies incrementally. Design a novel heuristic that balances cost minimization with \
memory feasibility to find low-cost valid solutions."""