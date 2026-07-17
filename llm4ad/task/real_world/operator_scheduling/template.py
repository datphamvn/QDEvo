# Module Name: template
# Description: Template program and task description for Operator Scheduling
#
# ------------------------------- Copyright --------------------------------
# Based on the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
# --------------------------------------------------------------------------

template_program = '''
import numpy as np

def compute_operation_priority(op_features: dict, schedule_state: dict) -> float:
    """
    Compute the priority score for scheduling an operation.
    Operations with higher priority scores are scheduled first when resources allow.
    
    This function is called during list scheduling to determine which ready operation
    (all predecessors have finished) should be scheduled next.
    
    Args:
        op_features: Dictionary containing features of the operation:
            - 'op_id': str, unique identifier of the operation
            - 'resource': str, resource type used by this operation (e.g., 'MUL', 'ADD')
            - 'delay': int, number of cycles this operation takes to execute
            - 'num_predecessors': int, number of predecessor operations
            - 'num_successors': int, number of successor operations
            - 'asap': int, As Soon As Possible time (earliest possible start)
            - 'alap': int, As Late As Possible time (latest possible start without increasing latency)
            - 'mobility': int, scheduling flexibility (alap - asap)
            - 'depth': int, longest path length from any source to this operation
            - 'height': int, longest path length from this operation to any sink
            
        schedule_state: Dictionary containing current scheduling state:
            - 'current_time': int, current time step in the scheduling process
            - 'num_scheduled': int, number of operations already scheduled
            - 'resource_usage': dict, current resource usage {resource_type: count}
    
    Returns:
        float: Priority score (higher = schedule this operation first)
    
    Note:
        - Operations on the critical path (low mobility) are often more urgent
        - Operations with many successors can unlock more parallelism
        - Resource contention should be considered
        - The 'height' feature indicates how many operations depend on this one
    """
    # Default baseline: prioritize by ALAP (smaller ALAP = more critical = higher priority)
    # Operations that must start soon to meet deadlines get higher priority
    priority = -op_features['alap']
    
    return priority
'''


task_description = """
Operator Scheduling for High-Level Synthesis

## Problem Description
Operator scheduling is a critical step in High-Level Synthesis (HLS) where we determine the 
exact clock cycle at which each operation in a Control Data Flow Graph (CDFG) is executed.
The CDFG represents operations (e.g., multiplications, additions) and their dependencies.

## Objective
Minimize the total latency L = max(start_time_i + delay_i) over all operations,
subject to:
1. Data dependencies: If operation A must complete before B starts, then start_A + delay_A ≤ start_B
2. Resource constraints: At each time step, the number of active operations per resource type 
   cannot exceed the available functional units

## Your Task
Design a heuristic function that determines the priority of each operation during list scheduling.
At each time step, the scheduler:
1. Identifies "ready" operations (all predecessors have finished)
2. Uses your priority function to rank them
3. Schedules highest-priority operations that fit within resource constraints
4. Advances time and repeats

Your function receives:
- Features of the operation (timing bounds, graph structure)
- Current state of the schedule (time, resource usage)

Return a priority score where higher values mean the operation should be scheduled first.

## Hints
Consider these factors when designing your priority function:
- ASAP/ALAP times: Operations with low mobility (alap - asap) are on or near the critical path
- Successors: Scheduling operations with many successors early can enable more parallelism
- Height: Operations with high height are far from completion and may need early scheduling
- Resource type: Balance usage across different resource types
- Delay: Long operations occupy resources for multiple cycles

Classic heuristics include:
- ALAP-based: Schedule critical operations first
- Mobility-based: Prioritize operations with less scheduling flexibility
- List scheduling variants: Combine multiple factors

Explore novel combinations to discover effective scheduling strategies!
"""