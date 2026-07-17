# Module Name: data_structures
# Description: Data structures for Operator Scheduling problem
#
# ------------------------------- Copyright --------------------------------
# Based on the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
# --------------------------------------------------------------------------

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Set, Optional
import numpy as np


@dataclass
class Operation:
    """An operation/node in the CDFG."""
    id: str                           # e.g., "n1", "MUL_0"
    resource: str                     # e.g., "mul", "MUL", "ADD"
    delay: int = 1                    # Execution delay in cycles
    predecessors: List[str] = field(default_factory=list)  # Predecessor node IDs
    successors: List[str] = field(default_factory=list)    # Successor node IDs
    start_time: int = -1              # Scheduled start time (-1 = not scheduled)
    
    # Computed bounds
    asap: int = 0                     # As Soon As Possible time
    alap: int = float('inf')          # As Late As Possible time
    in_degree: int = 0                # Number of unfinished predecessors
    
    def is_scheduled(self) -> bool:
        return self.start_time >= 0
    
    def finish_time(self) -> int:
        """Return the finish time (exclusive) of this operation."""
        if self.start_time < 0:
            return -1
        return self.start_time + self.delay


@dataclass
class SchedulingProblem:
    """Complete operator scheduling problem instance."""
    name: str
    operations: Dict[str, Operation]  # Map from op_id to Operation
    delays: Dict[str, int]            # Map from resource type to delay
    resources: Dict[str, int]         # Map from resource type to available units
    
    def num_operations(self) -> int:
        return len(self.operations)
    
    def get_operation(self, op_id: str) -> Operation:
        return self.operations[op_id]
    
    def get_delay(self, resource: str) -> int:
        return self.delays.get(resource, 1)
    
    def get_resource_limit(self, resource: str) -> int:
        return self.resources.get(resource, 1)


@dataclass
class Schedule:
    """A schedule mapping operations to start times."""
    start_times: Dict[str, int] = field(default_factory=dict)
    
    def set_start_time(self, op_id: str, time: int):
        self.start_times[op_id] = time
    
    def get_start_time(self, op_id: str) -> int:
        return self.start_times.get(op_id, -1)
    
    def get_latency(self, problem: SchedulingProblem) -> int:
        """Calculate the total latency of this schedule."""
        latency = 0
        for op_id, start_time in self.start_times.items():
            op = problem.get_operation(op_id)
            finish_time = start_time + op.delay
            latency = max(latency, finish_time)
        return latency
    
    def to_output_string(self) -> str:
        """Convert schedule to output format."""
        lines = []
        for op_id, start_time in sorted(self.start_times.items()):
            lines.append(f"{op_id}:{start_time}")
        return "\n".join(lines)


@dataclass
class OperationFeatures:
    """Features of an operation for the heuristic function."""
    op_id: str
    resource: str
    delay: int
    num_predecessors: int
    num_successors: int
    asap: int                  # As Soon As Possible time
    alap: int                  # As Late As Possible time
    mobility: int              # alap - asap (scheduling flexibility)
    depth: int                 # Longest path from any source to this node
    height: int                # Longest path from this node to any sink
    
    def to_dict(self) -> Dict:
        return {
            'op_id': self.op_id,
            'resource': self.resource,
            'delay': self.delay,
            'num_predecessors': self.num_predecessors,
            'num_successors': self.num_successors,
            'asap': self.asap,
            'alap': self.alap,
            'mobility': self.mobility,
            'depth': self.depth,
            'height': self.height
        }


@dataclass
class ScheduleState:
    """Current state during list scheduling."""
    current_time: int
    scheduled_ops: Set[str]           # IDs of already scheduled operations
    resource_usage: Dict[str, int]    # Current resource usage at this time step
    
    def to_dict(self) -> Dict:
        return {
            'current_time': self.current_time,
            'num_scheduled': len(self.scheduled_ops),
            'resource_usage': dict(self.resource_usage)
        }