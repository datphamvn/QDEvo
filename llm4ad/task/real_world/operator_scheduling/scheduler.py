# Module Name: scheduler
# Description: List scheduling algorithm for Operator Scheduling problem
#
# ------------------------------- Copyright --------------------------------
# Based on the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
# --------------------------------------------------------------------------

from __future__ import annotations
from typing import Dict, List, Set, Callable, Optional
from collections import defaultdict
import copy

from .data_structures import (
    Operation, SchedulingProblem, Schedule, 
    OperationFeatures, ScheduleState
)


def compute_asap_alap(problem: SchedulingProblem) -> None:
    """
    Compute ASAP (As Soon As Possible) and ALAP (As Late As Possible) times
    for all operations in the problem.
    
    Modifies operations in place.
    """
    ops = problem.operations
    
    # Compute ASAP times using topological order (forward pass)
    # ASAP[i] = max(ASAP[pred] + delay[pred]) for all predecessors
    for op in ops.values():
        op.asap = 0
    
    # Use Kahn's algorithm style iteration
    in_degree = {op_id: len(op.predecessors) for op_id, op in ops.items()}
    ready = [op_id for op_id, deg in in_degree.items() if deg == 0]
    
    while ready:
        op_id = ready.pop(0)
        op = ops[op_id]
        
        for succ_id in op.successors:
            succ = ops[succ_id]
            # Successor can start after this operation finishes
            succ.asap = max(succ.asap, op.asap + op.delay)
            in_degree[succ_id] -= 1
            if in_degree[succ_id] == 0:
                ready.append(succ_id)
    
    # Find maximum ASAP + delay to get the critical path length
    max_finish = 0
    for op in ops.values():
        max_finish = max(max_finish, op.asap + op.delay)
    
    # Compute ALAP times (backward pass)
    # ALAP[i] = min(ALAP[succ] - delay[i]) for all successors
    for op in ops.values():
        op.alap = max_finish - op.delay
    
    # Process in reverse topological order
    out_degree = {op_id: len(op.successors) for op_id, op in ops.items()}
    ready = [op_id for op_id, deg in out_degree.items() if deg == 0]
    
    while ready:
        op_id = ready.pop(0)
        op = ops[op_id]
        
        for pred_id in op.predecessors:
            pred = ops[pred_id]
            # Predecessor must finish before this operation starts
            pred.alap = min(pred.alap, op.alap - pred.delay)
            out_degree[pred_id] -= 1
            if out_degree[pred_id] == 0:
                ready.append(pred_id)


def compute_depth_height(problem: SchedulingProblem) -> Dict[str, tuple]:
    """
    Compute depth (longest path from source) and height (longest path to sink)
    for each operation.
    
    Returns:
        Dict mapping op_id to (depth, height) tuple
    """
    ops = problem.operations
    depth = {op_id: 0 for op_id in ops}
    height = {op_id: 0 for op_id in ops}
    
    # Compute depth (forward pass)
    in_degree = {op_id: len(op.predecessors) for op_id, op in ops.items()}
    ready = [op_id for op_id, deg in in_degree.items() if deg == 0]
    
    while ready:
        op_id = ready.pop(0)
        op = ops[op_id]
        
        for succ_id in op.successors:
            depth[succ_id] = max(depth[succ_id], depth[op_id] + 1)
            in_degree[succ_id] -= 1
            if in_degree[succ_id] == 0:
                ready.append(succ_id)
    
    # Compute height (backward pass)
    out_degree = {op_id: len(op.successors) for op_id, op in ops.items()}
    ready = [op_id for op_id, deg in out_degree.items() if deg == 0]
    
    while ready:
        op_id = ready.pop(0)
        op = ops[op_id]
        
        for pred_id in op.predecessors:
            height[pred_id] = max(height[pred_id], height[op_id] + 1)
            out_degree[pred_id] -= 1
            if out_degree[pred_id] == 0:
                ready.append(pred_id)
    
    return {op_id: (depth[op_id], height[op_id]) for op_id in ops}


def compute_operation_features(
    op: Operation, 
    problem: SchedulingProblem,
    depth_height: Dict[str, tuple]
) -> OperationFeatures:
    """
    Compute features for an operation.
    """
    depth, height = depth_height.get(op.id, (0, 0))
    
    return OperationFeatures(
        op_id=op.id,
        resource=op.resource,
        delay=op.delay,
        num_predecessors=len(op.predecessors),
        num_successors=len(op.successors),
        asap=op.asap,
        alap=op.alap,
        mobility=op.alap - op.asap,
        depth=depth,
        height=height
    )


def list_schedule(
    problem: SchedulingProblem,
    priority_func: Callable
) -> Schedule:
    """
    Perform list scheduling using the provided priority function.
    
    At each time step:
    1. Determine which operations are "ready" (all predecessors finished)
    2. Use priority_func to rank ready operations
    3. Schedule highest-priority operations that fit within resource constraints
    4. Advance time and repeat
    
    Args:
        problem: The scheduling problem
        priority_func: Function that takes (op_features_dict, schedule_state_dict) 
                      and returns a priority score (higher = schedule first)
    
    Returns:
        Schedule object with start times for all operations
    """
    # Compute ASAP/ALAP bounds
    compute_asap_alap(problem)
    
    # Compute depth/height for features
    depth_height = compute_depth_height(problem)
    
    # Initialize schedule
    schedule = Schedule()
    ops = problem.operations
    
    # Track which operations are scheduled
    scheduled: Set[str] = set()
    
    # Track remaining predecessors for each operation
    remaining_preds = {op_id: len(op.predecessors) for op_id, op in ops.items()}
    
    # Track when each operation finishes (for predecessor checking)
    finish_times: Dict[str, int] = {}
    
    # Resource usage over time: time -> resource -> count
    resource_usage_over_time: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    
    current_time = 0
    max_time = sum(op.delay for op in ops.values()) + 1  # Upper bound on schedule length
    
    while len(scheduled) < len(ops) and current_time < max_time:
        # Find ready operations (all predecessors have finished by current_time)
        ready_ops = []
        for op_id, op in ops.items():
            if op_id in scheduled:
                continue
            
            # Check if all predecessors have finished
            all_preds_done = True
            for pred_id in op.predecessors:
                if pred_id not in finish_times or finish_times[pred_id] > current_time:
                    all_preds_done = False
                    break
            
            if all_preds_done:
                ready_ops.append(op)
        
        if not ready_ops:
            # No operations ready at this time, advance time
            current_time += 1
            continue
        
        # Compute current resource usage at this time step
        current_resource_usage = dict(resource_usage_over_time[current_time])
        
        # Create schedule state
        schedule_state = ScheduleState(
            current_time=current_time,
            scheduled_ops=scheduled.copy(),
            resource_usage=current_resource_usage
        )
        
        # Compute priorities for ready operations
        priorities = []
        for op in ready_ops:
            features = compute_operation_features(op, problem, depth_height)
            try:
                priority = priority_func(features.to_dict(), schedule_state.to_dict())
            except Exception:
                # Fallback: prioritize by ALAP (smaller ALAP = more critical)
                priority = -op.alap
            priorities.append((priority, op))
        
        # Sort by priority (descending)
        priorities.sort(key=lambda x: -x[0])
        
        # Try to schedule operations in priority order
        scheduled_this_step = False
        for _, op in priorities:
            resource = op.resource
            limit = problem.get_resource_limit(resource)
            
            # Check resource availability for all cycles this operation will use
            can_schedule = True
            for t in range(current_time, current_time + op.delay):
                if resource_usage_over_time[t][resource] >= limit:
                    can_schedule = False
                    break
            
            if can_schedule:
                # Schedule this operation
                schedule.set_start_time(op.id, current_time)
                scheduled.add(op.id)
                finish_times[op.id] = current_time + op.delay
                
                # Update resource usage for all cycles this operation uses
                for t in range(current_time, current_time + op.delay):
                    resource_usage_over_time[t][resource] += 1
                
                scheduled_this_step = True
        
        if not scheduled_this_step:
            # Couldn't schedule anything, advance time
            current_time += 1
        # If we scheduled something, try again at the same time step
        # (there might be more operations that can fit)
    
    return schedule


def verify_schedule(
    problem: SchedulingProblem,
    schedule: Schedule
) -> tuple:
    """
    Verify that a schedule satisfies all constraints.
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    ops = problem.operations
    
    # Check that all operations are scheduled
    for op_id in ops:
        if schedule.get_start_time(op_id) < 0:
            return False, f"Operation {op_id} is not scheduled"
    
    # Check dependency constraints
    for op_id, op in ops.items():
        op_start = schedule.get_start_time(op_id)
        op_finish = op_start + op.delay
        
        for succ_id in op.successors:
            succ_start = schedule.get_start_time(succ_id)
            if op_finish > succ_start:
                return False, (
                    f"Dependency constraint violated: {op_id} finishes at {op_finish} "
                    f"but {succ_id} starts at {succ_start}"
                )
    
    # Determine final latency
    final_time = 0
    for op_id, op in ops.items():
        finish_time = schedule.get_start_time(op_id) + op.delay
        final_time = max(final_time, finish_time)
    
    # Check resource constraints at each time step
    for t in range(final_time + 1):
        resource_usage = defaultdict(int)
        
        for op_id, op in ops.items():
            start = schedule.get_start_time(op_id)
            finish = start + op.delay
            
            if start <= t < finish:
                resource_usage[op.resource] += 1
        
        for resource, count in resource_usage.items():
            limit = problem.get_resource_limit(resource)
            if count > limit:
                return False, (
                    f"Resource constraint violated for {resource} at time {t}: "
                    f"used {count}, available {limit}"
                )
    
    return True, ""


def evaluate_schedule(
    problem: SchedulingProblem,
    schedule: Schedule
) -> int:
    """
    Calculate the latency of a schedule.
    
    Latency = max(start_time + delay) over all operations.
    
    Args:
        problem: The scheduling problem
        schedule: The schedule to evaluate
        
    Returns:
        The latency (int)
    """
    latency = 0
    for op_id, op in problem.operations.items():
        start_time = schedule.get_start_time(op_id)
        if start_time >= 0:
            finish_time = start_time + op.delay
            latency = max(latency, finish_time)
    return latency