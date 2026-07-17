# Module Name: parser
# Description: Parse JSON files for Operator Scheduling problem
#
# ------------------------------- Copyright --------------------------------
# Based on the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
# --------------------------------------------------------------------------

from __future__ import annotations
import json
from typing import Dict, Tuple
from .data_structures import Operation, SchedulingProblem, Schedule


def parse_json(filename: str) -> SchedulingProblem:
    """
    Parse a JSON file and build the scheduling problem.
    
    Args:
        filename: Path to the JSON file
        
    Returns:
        SchedulingProblem object
    """
    with open(filename, 'r') as f:
        data = json.load(f)
    
    name = data.get('name', 'unknown')
    delays = data.get('delay', {})
    resources = data.get('resource', {})
    
    # Create operations
    operations = {}
    for node_info in data.get('nodes', []):
        if len(node_info) >= 2:
            node_id = node_info[0]
            resource = node_info[1]
            delay = delays.get(resource, 1)
            
            op = Operation(
                id=node_id,
                resource=resource,
                delay=delay
            )
            operations[node_id] = op
    
    # Add edges (predecessors and successors)
    for edge_info in data.get('edges', []):
        if len(edge_info) >= 2:
            src = edge_info[0]
            dst = edge_info[1]
            
            if src in operations and dst in operations:
                operations[src].successors.append(dst)
                operations[dst].predecessors.append(src)
    
    # Initialize in-degrees
    for op in operations.values():
        op.in_degree = len(op.predecessors)
    
    return SchedulingProblem(
        name=name,
        operations=operations,
        delays=delays,
        resources=resources
    )


def parse_schedule(filename: str) -> Schedule:
    """
    Parse a schedule file.
    
    Format: node_id:start_time (one per line)
    
    Args:
        filename: Path to the schedule file
        
    Returns:
        Schedule object
    """
    schedule = Schedule()
    
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split(':')
            if len(parts) == 2:
                node_id = parts[0]
                try:
                    start_time = int(parts[1])
                    schedule.set_start_time(node_id, start_time)
                except ValueError:
                    pass
    
    return schedule


def write_schedule(schedule: Schedule, filename: str):
    """
    Write a schedule to a file.
    
    Args:
        schedule: The schedule to write
        filename: Output file path
    """
    with open(filename, 'w') as f:
        f.write(schedule.to_output_string())