"""
Data loader for Intra-Op Parallel problem instances.
Loads instances from local data folder (downloaded from HuggingFace).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class Strategy:
    cost: int
    usage: Optional[int] = None  # Usage is optional for edges
    num_id: Optional[int] = None

    def __lt__(self, other):
        return self.usage < other.usage


@dataclass
class Edge:
    nodes: List[int]
    strategies: List[Strategy] = field(default_factory=list)


@dataclass
class Node:
    interval: Tuple[int, int]
    strategies: List[Strategy] = field(default_factory=list)
    edges: List[Edge] = field(default_factory=list)


@dataclass
class Problem:
    name: str
    nodes: List[Node] = field(default_factory=list)
    edges: List[Edge] = field(default_factory=list)
    usage_limit: Optional[int] = None
    strategies_to_node: Dict[int, Tuple[int, int]] = field(default_factory=dict)

    def set_strategy_ids(self):
        count = 0
        for node_idx, node in enumerate(self.nodes):
            for s_idx, s in enumerate(node.strategies):
                s.num_id = count
                self.strategies_to_node[count] = (node_idx, s_idx)
                count += 1


@dataclass
class Solution:
    strategies: List[int]  # Index of strategy chosen for each node


def transpose(col_major: List, rows: int, cols: int) -> List:
    """Transpose a flattened matrix from column-major to row-major order."""
    assert len(col_major) == rows * cols, "Invalid dimensions."

    row_major = [0] * (rows * cols)
    for i in range(rows):
        for j in range(cols):
            col_index = j * rows + i
            row_index = i * cols + j
            row_major[row_index] = col_major[col_index]

    return row_major


def load_problem(filename: str) -> Problem:
    """Load a problem instance from a JSON file."""
    with open(filename, 'r') as f:
        data = json.load(f)

    prob_data = data["problem"]
    problem = Problem(name=prob_data["name"])

    # Parse nodes
    for interval in prob_data["nodes"]["intervals"]:
        problem.nodes.append(Node(interval=tuple(interval)))

    for node_idx, (costs, usages) in enumerate(
            zip(prob_data["nodes"]["costs"], prob_data["nodes"]["usages"])):
        node = problem.nodes[node_idx]
        for cost, usage in zip(costs, usages):
            node.strategies.append(Strategy(cost=cost, usage=usage))

    # Parse edges
    seen_edges = {}
    edge_idx = 0
    for edge_nodes, costs in zip(prob_data["edges"]["nodes"],
                                 prob_data["edges"]["costs"]):
        edge = Edge(nodes=list(edge_nodes))

        # Get edges in interval order (topological)
        n0, n1 = edge.nodes
        if problem.nodes[n0].interval[0] > problem.nodes[n1].interval[0]:
            edge.nodes.reverse()
            n0, n1 = edge.nodes
            costs = transpose(costs, len(problem.nodes[n0].strategies),
                              len(problem.nodes[n1].strategies))

        # Check if seen edge (merge duplicate edges)
        edge_id = (n0, n1)
        if edge_id in seen_edges:
            old_edge_idx = seen_edges[edge_id]
            for i, s in enumerate(problem.edges[old_edge_idx].strategies):
                s.cost += costs[i]
        else:
            # Mark edge as seen
            seen_edges[edge_id] = edge_idx

            # Create new edge
            problem.edges.append(edge)
            problem.nodes[n0].edges.append(edge)
            problem.nodes[n1].edges.append(edge)
            for cost in costs:
                edge.strategies.append(Strategy(cost=cost))
            edge_idx += 1

    # Parse usage limit
    problem.usage_limit = prob_data.get("usage_limit")
    problem.set_strategy_ids()

    return problem


def load_solution(filename: str) -> Solution:
    """Load a solution from a file."""
    with open(filename, 'r') as file:
        content = file.read().strip()

        if content.startswith('[') and content.endswith(']'):
            content = content[1:-1]

        numbers = [int(num.strip()) for num in content.split(',')]

    return Solution(numbers)


class GetData:
    """Load intra-op parallel instances from local data directory."""
    
    def __init__(self, data_path: str = 'data/intra_op_parallel', split: str = 'demo'):
        """
        Initialize the data loader.
        
        Args:
            data_path: Path to the intra_op_parallel data folder
            split: Which split to load ('demo' for training, 'eval' for testing)
        """
        self.data_path = Path(data_path)
        self.split = split
        
    def load_instances(self) -> Dict[str, Problem]:
        """
        Load all instances from the specified split.
        
        Returns:
            Dictionary mapping instance name to Problem object
        """
        instances = {}
        split_path = self.data_path / self.split
        
        if not split_path.exists():
            raise FileNotFoundError(f"Data path not found: {split_path}")
        
        for json_file in sorted(split_path.glob('*.json')):
            instance_name = json_file.stem
            problem = load_problem(str(json_file))
            instances[instance_name] = problem
        
        return instances
    
    def get_instance_names(self) -> List[str]:
        """Get list of all instance names in the split."""
        split_path = self.data_path / self.split
        if not split_path.exists():
            return []
        return [f.stem for f in sorted(split_path.glob('*.json'))]


if __name__ == '__main__':
    # Test the data loader
    loader = GetData('data/intra_op_parallel', split='demo')
    try:
        instances = loader.load_instances()
        print(f"Loaded {len(instances)} instances:")
        for name, problem in instances.items():
            print(f"  {name}: {len(problem.nodes)} nodes, {len(problem.edges)} edges, limit={problem.usage_limit}")
    except FileNotFoundError as e:
        print(f"Data not found: {e}")
        print("Please download the data from HuggingFace first.")