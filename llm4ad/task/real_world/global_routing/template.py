# Module Name: template
# Description: Template program and task description for Global Routing
#
# ------------------------------- Copyright --------------------------------
# Based on the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
# --------------------------------------------------------------------------

template_program = '''
import numpy as np

def compute_net_priority(net_features: dict, congestion_map: np.ndarray) -> float:
    """
    Compute the priority score for routing a net.
    Nets with higher priority scores are routed first.
    
    The order in which nets are routed significantly affects the final solution quality.
    Nets routed earlier have more routing resources available, while later nets
    may face congestion from previously routed nets.
    
    Args:
        net_features: Dictionary containing features of the net:
            - 'net_idx': int, index of the net
            - 'hpwl': int, half-perimeter wire length (bounding box perimeter / 2)
            - 'num_pins': int, number of pins in the net
            - 'bbox_width': int, width of the bounding box
            - 'bbox_height': int, height of the bounding box
            - 'min_layer': int, minimum layer index of pin access points
            - 'max_layer': int, maximum layer index of pin access points
            
        congestion_map: 3D numpy array of shape (num_layers, grid_x, grid_y)
            containing the current congestion ratio (demand/capacity) at each gcell.
            Values > 1.0 indicate overflow.
    
    Returns:
        float: Priority score (higher = route this net earlier)
    
    Note:
        - A common heuristic is to route smaller nets first (smaller HPWL)
        - Nets in congested regions may need different handling
        - Multi-pin nets may be more critical to route early
        - The layer span of pins can indicate routing complexity
    """
    # Default baseline: prioritize smaller nets (smaller HPWL routes first)
    # Negative HPWL because higher priority = route first
    priority = -net_features['hpwl']
    
    return priority
'''


task_description = """
Global Routing for VLSI Circuits

## Problem Description
Global routing is a critical step in VLSI physical design where we determine approximate paths 
for interconnecting signal nets across a chip layout represented as a 3D grid. Each net connects 
multiple pins, and the routing must respect layer-specific preferred directions (horizontal or vertical) 
and capacity constraints.

## Objective
Minimize the total routing cost, which is the sum of:
1. Wirelength cost: Total wire length × unit length cost
2. Via cost: Number of layer changes × unit via cost  
3. Overflow cost: Exponential penalty for exceeding edge capacities

## Your Task
Design a heuristic function that determines the order in which nets should be routed.
The routing order significantly impacts solution quality because:
- Nets routed earlier have more available resources
- Later nets may face congestion from previously routed nets
- Poor ordering can lead to unroutable nets or excessive detours

Your function receives:
- Features of the net (size, complexity, pin locations)
- Current congestion map showing which regions are already congested

Return a priority score where higher values mean the net should be routed earlier.

## Hints
Consider these factors when designing your priority function:
- Net size (HPWL): Smaller nets may be easier to route but less critical
- Pin count: Multi-pin nets have more complex routing requirements
- Bounding box aspect ratio: Long thin nets vs. square nets route differently
- Congestion in the net's region: Avoid routing through already congested areas
- Layer span: Nets spanning many layers may need more vias

Explore novel combinations of these features to discover effective routing orderings.
"""
