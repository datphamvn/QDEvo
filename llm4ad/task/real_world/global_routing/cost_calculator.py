# Module Name: cost_calculator
# Description: Calculate routing cost for Global Routing solutions
#
# ------------------------------- Copyright --------------------------------
# Based on the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
# --------------------------------------------------------------------------

from __future__ import annotations
import numpy as np
from typing import List, Tuple, Dict
from .data_structures import (
    GridGraph, Net, RoutingSolution, NetRoute, Direction
)


def calculate_routing_cost(
    grid: GridGraph,
    solution: RoutingSolution
) -> Tuple[float, Dict[str, float]]:
    """
    Calculate the total routing cost for a solution.
    
    Formula:
    S = C_wire × TotalWL + C_via × ViaCount + Score_overflow
    
    where Score_overflow = sum of OFWeight[layer] × exp(0.5 × (demand - capacity))
                          for all edges where demand > capacity
    
    Args:
        grid: The routing grid with capacity information
        solution: The routing solution
        
    Returns:
        Tuple of (total_cost, cost_breakdown_dict)
    """
    # Reset and recalculate demand from solution
    wire_demand = np.zeros((grid.num_layers, grid.num_gridx, grid.num_gridy), dtype=np.float32)
    
    total_wl = 0.0
    via_count = 0
    
    for net_route in solution.net_routes:
        for seg in net_route.segments:
            if seg.is_via():
                # Count vias
                via_count += (seg.zh - seg.zl)
                
            elif seg.is_horizontal():
                # Horizontal wire
                z = seg.zl
                y = seg.yl
                for x in range(seg.xl, seg.xh):
                    wire_demand[z, x, y] += 1
                    total_wl += grid.cell_width(x)
                    
            elif seg.is_vertical():
                # Vertical wire
                z = seg.zl
                x = seg.xl
                for y in range(seg.yl, seg.yh):
                    wire_demand[z, x, y] += 1
                    total_wl += grid.cell_height(y)
    
    # Calculate overflow cost
    overflow_cost = 0.0
    layer_overflows = {}
    
    for z in range(grid.num_layers):
        if not grid.is_routing_layer(z):
            continue
            
        layer_overflow = 0.0
        
        for x in range(grid.num_gridx):
            for y in range(grid.num_gridy):
                demand = 2 * wire_demand[z, x, y]  # Match C++ evaluator (multiplied by 2)
                capacity = grid.get_capacity(x, y, z)
                
                if capacity > 0.001:
                    overflow = demand - 2 * capacity
                    if overflow > 0:
                        layer_overflow += np.exp(0.5 * overflow / 2)
                elif capacity >= 0 and demand > 0:
                    layer_overflow += np.exp(0.5 * demand / 2)
        
        overflow_cost += layer_overflow * grid.overflow_weights[z]
        layer_overflows[f"layer_{z}"] = layer_overflow
    
    # Calculate component costs
    wl_cost = total_wl * grid.unit_length_cost
    via_cost_total = via_count * grid.unit_via_cost
    
    total_cost = wl_cost + via_cost_total + overflow_cost
    
    cost_breakdown = {
        'total_cost': total_cost,
        'wirelength_cost': wl_cost,
        'via_cost': via_cost_total,
        'overflow_cost': overflow_cost,
        'total_wirelength': total_wl,
        'via_count': via_count,
        **layer_overflows
    }
    
    return total_cost, cost_breakdown


def check_connectivity(net: Net, net_route: NetRoute, grid: GridGraph) -> bool:
    """
    Check if a routing solution correctly connects all pins of a net.
    
    Args:
        net: The net with pins
        net_route: The routing solution for this net
        grid: The routing grid
        
    Returns:
        True if all pins are connected, False otherwise
    """
    if len(net.pins) <= 1:
        return True
    
    if len(net_route.segments) == 0:
        return False
    
    # Build connectivity graph from segments
    # Use a 3D grid to track which cells are touched by the route
    visited = {}  # (x, y, z) -> net_idx for this route
    
    mark = 0  # Use 0 as the marker for this net
    traced_mark = 1  # Use 1 as the traced marker
    
    # Mark all cells touched by segments
    for seg in net_route.segments:
        if seg.is_via():
            for z in range(seg.zl, seg.zh + 1):
                visited[(seg.xl, seg.yl, z)] = mark
        elif seg.is_horizontal():
            for x in range(seg.xl, seg.xh + 1):
                visited[(x, seg.yl, seg.zl)] = mark
        elif seg.is_vertical():
            for y in range(seg.yl, seg.yh + 1):
                visited[(seg.xl, y, seg.zl)] = mark
    
    # BFS from first pin's access points
    if len(net.pins) == 0:
        return True
    
    stack = []
    for access in net.pins[0].access_points:
        key = (access.x, access.y, access.z)
        if key in visited and visited[key] == mark:
            visited[key] = traced_mark
            stack.append(key)
    
    # Propagate through connected cells
    while stack:
        x, y, z = stack.pop()
        
        direction = grid.get_direction(z)
        
        # Check horizontal neighbors
        if direction == Direction.HORIZONTAL:
            for dx in [-1, 1]:
                nx = x + dx
                if 0 <= nx < grid.num_gridx:
                    key = (nx, y, z)
                    if key in visited and visited[key] == mark:
                        visited[key] = traced_mark
                        stack.append(key)
        
        # Check vertical neighbors
        elif direction == Direction.VERTICAL:
            for dy in [-1, 1]:
                ny = y + dy
                if 0 <= ny < grid.num_gridy:
                    key = (x, ny, z)
                    if key in visited and visited[key] == mark:
                        visited[key] = traced_mark
                        stack.append(key)
        
        # Check via neighbors (up/down)
        for dz in [-1, 1]:
            nz = z + dz
            if 0 <= nz < grid.num_layers:
                key = (x, y, nz)
                if key in visited and visited[key] == mark:
                    visited[key] = traced_mark
                    stack.append(key)
    
    # Check if all other pins are connected
    for pin_idx in range(1, len(net.pins)):
        pin = net.pins[pin_idx]
        connected = False
        for access in pin.access_points:
            key = (access.x, access.y, access.z)
            if key in visited and visited[key] == traced_mark:
                connected = True
                break
        if not connected:
            return False
    
    return True


def count_open_nets(nets: List[Net], solution: RoutingSolution, grid: GridGraph) -> int:
    """
    Count number of nets that are not properly connected.
    """
    open_count = 0
    
    # Build name to route mapping
    route_map = {route.net_name: route for route in solution.net_routes}
    
    for net in nets:
        route = route_map.get(net.name)
        if route is None or not check_connectivity(net, route, grid):
            open_count += 1
    
    return open_count
