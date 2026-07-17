"""
Verifier for E-Graph extraction solutions.

Checks the four constraints:
1. Root-selection: Each root e-class has exactly one selected node
2. Child-selection: For each selected node, each child e-class has exactly one selected node  
3. Acyclicity: No cycles in the selected subgraph
4. Integrity: All selected node IDs exist in the graph

This module can be used standalone or imported by the evaluator.
"""

from __future__ import annotations
import json
import ast
from collections import defaultdict
from typing import Dict, List, Set, Tuple


def load_graph(path: str) -> Tuple[Dict[str, dict], Set[str]]:
    """
    Load e-graph from JSON file.
    
    Returns:
        Tuple of (nodes_dict, root_eclasses_set)
    """
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    try:
        return data['nodes'], set(data['root_eclasses'])
    except (KeyError, TypeError):
        raise ValueError("JSON must contain 'nodes' and 'root_eclasses'")


def load_solution(path: str) -> List[str]:
    """
    Load solution from file.
    Solution should be a list of node IDs as a string representation.
    """
    with open(path, 'rb') as f:
        content = f.read()
        obj = ast.literal_eval(content.decode('utf-8'))
    
    if not isinstance(obj, (list, set, tuple)):
        raise TypeError("Solution must be a list/tuple/set of node IDs")
    return list(obj)


def _build_aux(nodes: Dict[str, dict]) -> Tuple[Dict[str, List[str]], Dict[str, Set[str]]]:
    """
    Build auxiliary data structures for verification.
    
    Returns:
        Tuple of:
        - eclass_to_nodes: Map from e-class ID to list of node IDs
        - child_ecs_of_node: Map from node ID to set of child e-class IDs
    """
    eclass_to_nodes: Dict[str, List[str]] = defaultdict(list)
    child_ecs_of_node: Dict[str, Set[str]] = {}
    
    for node_id, node_info in nodes.items():
        ec = node_info['eclass']
        eclass_to_nodes[ec].append(node_id)
        
        child_ecs: Set[str] = set()
        for child in node_info.get('children', []):
            if child not in nodes:
                raise ValueError(f"Node '{node_id}' references unknown child '{child}'")
            child_ecs.add(nodes[child]['eclass'])
        child_ecs_of_node[node_id] = child_ecs
    
    return dict(eclass_to_nodes), child_ecs_of_node


def verify(input_file: str, output_file: str) -> Tuple[bool, str]:
    """
    Verify a solution against the e-graph constraints.
    
    Args:
        input_file: Path to the e-graph JSON file
        output_file: Path to the solution file
        
    Returns:
        Tuple of (is_valid, violation_message)
    """
    nodes, root_eclasses = load_graph(input_file)
    selected_nodes = load_solution(output_file)
    
    violations = ""
    selected_set: Set[str] = set(selected_nodes)
    
    # Integrity check: unknown node IDs
    unknown = [n for n in selected_set if n not in nodes]
    for n in unknown:
        violations += f"Unknown node selected: '{n}'\n"
    
    # Build helper structures
    eclass_to_nodes, child_ecs = _build_aux(nodes)
    
    # Map e-class -> selected nodes in that e-class
    selected_by_ec: Dict[str, List[str]] = defaultdict(list)
    for node_id in selected_set & nodes.keys():
        selected_by_ec[nodes[node_id]['eclass']].append(node_id)
    
    # 1. Root selection: each root e-class has exactly 1 selected node
    for ec in root_eclasses:
        cnt = len(selected_by_ec.get(ec, []))
        if cnt != 1:
            violations += f"Root e-class '{ec}' has {cnt} selected nodes (expected 1).\n"
    
    # 2. Child selection: for each selected node, each child e-class has exactly 1 selected
    for node_id in selected_set & nodes.keys():
        for child_ec in child_ecs[node_id]:
            cnt = len(selected_by_ec.get(child_ec, []))
            if cnt != 1:
                violations += f"Node '{node_id}': child e-class '{child_ec}' has {cnt} selected nodes (expected 1).\n"
    
    # 3. Acyclicity: check for cycles in the selected subgraph
    adj: Dict[str, List[str]] = defaultdict(list)
    for node_id in selected_set & nodes.keys():
        for child_ec in child_ecs[node_id]:
            child_list = selected_by_ec.get(child_ec, [])
            if child_list:
                adj[node_id].append(child_list[0])
    
    def _has_cycle() -> bool:
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {n: WHITE for n in selected_set}
        
        def dfs(u: str) -> bool:
            color[u] = GRAY
            for v in adj.get(u, []):
                if color[v] == GRAY:
                    return True
                if color[v] == WHITE and dfs(v):
                    return True
            color[u] = BLACK
            return False
        
        return any(dfs(n) for n in selected_set if color[n] == WHITE)
    
    if _has_cycle():
        violations += "Selected sub-graph contains cycles (acyclicity violated).\n"
    
    is_valid = len(violations) == 0
    return is_valid, violations.strip()


def verify_from_data(nodes: Dict[str, dict], 
                     root_eclasses: List[str],
                     selected_nodes: List[str]) -> Tuple[bool, str]:
    """
    Verify a solution using in-memory data structures.
    
    Args:
        nodes: Dictionary of node_id -> node_info
        root_eclasses: List of root e-class IDs
        selected_nodes: List of selected node IDs
        
    Returns:
        Tuple of (is_valid, violation_message)
    """
    violations = ""
    selected_set: Set[str] = set(selected_nodes)
    
    # Integrity check
    unknown = [n for n in selected_set if n not in nodes]
    for n in unknown:
        violations += f"Unknown node selected: '{n}'\n"
    
    # Build helpers
    eclass_to_nodes, child_ecs = _build_aux(nodes)
    
    selected_by_ec: Dict[str, List[str]] = defaultdict(list)
    for node_id in selected_set & nodes.keys():
        selected_by_ec[nodes[node_id]['eclass']].append(node_id)
    
    # 1. Root selection
    for ec in root_eclasses:
        cnt = len(selected_by_ec.get(ec, []))
        if cnt != 1:
            violations += f"Root e-class '{ec}' has {cnt} selected nodes (expected 1).\n"
    
    # 2. Child selection
    for node_id in selected_set & nodes.keys():
        for child_ec in child_ecs.get(node_id, set()):
            cnt = len(selected_by_ec.get(child_ec, []))
            if cnt != 1:
                violations += f"Node '{node_id}': child e-class '{child_ec}' has {cnt} selected (expected 1).\n"
    
    # 3. Acyclicity
    adj: Dict[str, List[str]] = defaultdict(list)
    for node_id in selected_set & nodes.keys():
        for child_ec in child_ecs.get(node_id, set()):
            child_list = selected_by_ec.get(child_ec, [])
            if child_list:
                adj[node_id].append(child_list[0])
    
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {n: WHITE for n in selected_set}
    
    def dfs(u: str) -> bool:
        color[u] = GRAY
        for v in adj.get(u, []):
            if color[v] == GRAY:
                return True
            if color[v] == WHITE and dfs(v):
                return True
        color[u] = BLACK
        return False
    
    has_cycle = any(dfs(n) for n in selected_set if color[n] == WHITE)
    if has_cycle:
        violations += "Selected sub-graph contains cycles (acyclicity violated).\n"
    
    return len(violations) == 0, violations.strip()


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <input_file> <output_file>")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    try:
        valid, violations = verify(input_file, output_file)
        print(f"Verification result: {'VALID' if valid else 'INVALID'}")
        if violations:
            print(f"Violations:\n{violations}")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)