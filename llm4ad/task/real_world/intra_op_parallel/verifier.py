"""
Verifier for Intra-Op Parallel solutions.

Checks:
1. Solution length matches number of nodes
2. All strategy indices are valid
3. Usage limits are respected at all time points
4. Edge strategy indices are valid
"""

from __future__ import annotations
from typing import List, Tuple

try:
    from .get_instance import Problem, Solution, load_problem, load_solution
except ImportError:
    from get_instance import Problem, Solution, load_problem, load_solution


def check_usage_legal(problem: Problem, solution: Solution) -> List[int]:
    """
    Check that a solution respects usage limits.
    
    Returns:
        List of time points where usage limit is exceeded (empty if legal)
    """
    if problem.usage_limit is None:
        return []
    
    max_time = max(node.interval[1] for node in problem.nodes)
    total_usages = [0] * max_time

    illegal_times = []
    for node_idx, strategy_idx in enumerate(solution.strategies):
        node = problem.nodes[node_idx]
        strategy = node.strategies[strategy_idx]

        if strategy.usage is not None:
            for t in range(node.interval[0], node.interval[1]):
                total_usages[t] += strategy.usage
                if total_usages[t] > problem.usage_limit:
                    if t not in illegal_times:
                        illegal_times.append(t)

    return illegal_times


def verify(input_file: str, output_file: str) -> Tuple[bool, str]:
    """
    Verify a solution against the problem constraints.
    
    Args:
        input_file: Path to the problem JSON file
        output_file: Path to the solution file
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    problem = load_problem(input_file)
    solution = load_solution(output_file)

    # Check solution length
    if len(solution.strategies) != len(problem.nodes):
        return False, f"Solution length {len(solution.strategies)} does not match number of nodes {len(problem.nodes)}"

    # Check usage limits
    illegal_times = check_usage_legal(problem, solution)
    if len(illegal_times) != 0:
        return False, f"Solution is not usage-legal at times {illegal_times}."

    # Check node strategy indices
    for node_idx, strategy_idx in enumerate(solution.strategies):
        node = problem.nodes[node_idx]
        if not (0 <= strategy_idx < len(node.strategies)):
            return False, f"Strategy index {strategy_idx} out of range for node {node_idx}."

    # Check edge strategy indices
    for edge in problem.edges:
        strategy_idx = 0
        for node_idx in edge.nodes:
            strategy_idx *= len(problem.nodes[node_idx].strategies)
            strategy_idx += solution.strategies[node_idx]

        if not (0 <= strategy_idx < len(edge.strategies)):
            return False, f"Strategy index {strategy_idx} out of range for edge with nodes {edge.nodes}."

    return True, ""


def verify_from_data(problem: Problem, solution_strategies: List[int]) -> Tuple[bool, str]:
    """
    Verify a solution using in-memory data structures.
    
    Args:
        problem: The Problem object
        solution_strategies: List of strategy indices
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    solution = Solution(strategies=solution_strategies)
    
    # Check solution length
    if len(solution.strategies) != len(problem.nodes):
        return False, f"Solution length {len(solution.strategies)} does not match number of nodes {len(problem.nodes)}"

    # Check usage limits
    illegal_times = check_usage_legal(problem, solution)
    if len(illegal_times) != 0:
        return False, f"Solution is not usage-legal at times {illegal_times}."

    # Check node strategy indices
    for node_idx, strategy_idx in enumerate(solution.strategies):
        node = problem.nodes[node_idx]
        if not (0 <= strategy_idx < len(node.strategies)):
            return False, f"Strategy index {strategy_idx} out of range for node {node_idx}."

    # Check edge strategy indices
    for edge in problem.edges:
        strategy_idx = 0
        for node_idx in edge.nodes:
            strategy_idx *= len(problem.nodes[node_idx].strategies)
            strategy_idx += solution.strategies[node_idx]

        if not (0 <= strategy_idx < len(edge.strategies)):
            return False, f"Strategy index {strategy_idx} out of range for edge with nodes {edge.nodes}."

    return True, ""


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <input_file> <output_file>")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    try:
        valid, error_msg = verify(input_file, output_file)
        print(f"Verification result: {'VALID' if valid else 'INVALID'}")
        if error_msg:
            print(f"Message: {error_msg}")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)