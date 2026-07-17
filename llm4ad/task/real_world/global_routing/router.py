# Module Name: router
# Description: Simple A* maze router for Global Routing
#
# ------------------------------- Copyright --------------------------------
# Based on the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
# --------------------------------------------------------------------------

from __future__ import annotations
import heapq
import numpy as np
from typing import List, Set, Tuple, Dict, Optional
from .data_structures import (
    GridGraph, Net, Pin, Point3D, Direction, 
    Segment, NetRoute, RoutingSolution, NetFeatures
)


class MazeRouter:
    """
    A* maze router for global routing.
    Routes one net at a time, updating congestion.
    """
    
    def __init__(self, grid: GridGraph, congestion_weight: float = 1.0):
        """
        Initialize the router.
        
        Args:
            grid: The routing grid graph
            congestion_weight: Weight for congestion penalty in cost function
        """
        self.grid = grid
        self.congestion_weight = congestion_weight
        
    def get_neighbors(self, pos: Point3D) -> List[Tuple[Point3D, float, str]]:
        """
        Get valid neighboring positions from current position.
        
        Returns list of (neighbor, edge_cost, move_type)
        """
        neighbors = []
        x, y, z = pos.x, pos.y, pos.z
        
        # Check layer direction for horizontal/vertical moves
        direction = self.grid.get_direction(z)
        
        if direction == Direction.HORIZONTAL:
            # Can move left/right on horizontal layers
            if x > 0:
                cost = self._edge_cost(x - 1, y, z, 'h')
                neighbors.append((Point3D(x - 1, y, z), cost, 'h'))
            if x < self.grid.num_gridx - 1:
                cost = self._edge_cost(x, y, z, 'h')
                neighbors.append((Point3D(x + 1, y, z), cost, 'h'))
                
        elif direction == Direction.VERTICAL:
            # Can move up/down on vertical layers
            if y > 0:
                cost = self._edge_cost(x, y - 1, z, 'v')
                neighbors.append((Point3D(x, y - 1, z), cost, 'v'))
            if y < self.grid.num_gridy - 1:
                cost = self._edge_cost(x, y, z, 'v')
                neighbors.append((Point3D(x, y + 1, z), cost, 'v'))
        
        # Via moves (up/down between layers)
        if z > 0:
            via_cost = self.grid.unit_via_cost
            neighbors.append((Point3D(x, y, z - 1), via_cost, 'via'))
        if z < self.grid.num_layers - 1:
            via_cost = self.grid.unit_via_cost
            neighbors.append((Point3D(x, y, z + 1), via_cost, 'via'))
        
        return neighbors
    
    def _edge_cost(self, x: int, y: int, z: int, edge_type: str) -> float:
        """
        Calculate edge cost including wirelength and congestion penalty.
        """
        # Base wirelength cost
        if edge_type == 'h':
            length = self.grid.cell_width(x) if x < len(self.grid.x_coords) - 1 else 1
        elif edge_type == 'v':
            length = self.grid.cell_height(y) if y < len(self.grid.y_coords) - 1 else 1
        else:
            length = 0
        
        base_cost = length * self.grid.unit_length_cost
        
        # Congestion penalty
        capacity = self.grid.get_capacity(x, y, z)
        demand = self.grid.demand[z, x, y]
        
        if capacity > 0:
            congestion_ratio = demand / capacity
            if congestion_ratio > 0.8:
                # Exponential penalty for near-overflow edges
                overflow_penalty = self.grid.overflow_weights[z] * np.exp(0.5 * (demand - capacity))
                base_cost += self.congestion_weight * overflow_penalty
        elif capacity == 0 and demand > 0:
            # High penalty for already blocked edges
            base_cost += 1000.0
        
        return base_cost
    
    def _heuristic(self, pos: Point3D, targets: Set[Point3D]) -> float:
        """
        Heuristic function: minimum Manhattan distance to any target.
        """
        min_dist = float('inf')
        for target in targets:
            dist = abs(pos.x - target.x) + abs(pos.y - target.y) + abs(pos.z - target.z)
            min_dist = min(min_dist, dist)
        return min_dist * self.grid.unit_length_cost
    
    def route_net(self, net: Net) -> Optional[NetRoute]:
        """
        Route a single net using A* search.
        Builds a Steiner tree connecting all pins.
        
        Returns:
            NetRoute if successful, None otherwise
        """
        if len(net.pins) == 0:
            return NetRoute(net.name)
        
        if len(net.pins) == 1:
            # Single pin net - no routing needed
            return NetRoute(net.name)
        
        route = NetRoute(net.name)
        
        # Get all access points
        all_access_points = []
        for pin in net.pins:
            all_access_points.extend(pin.access_points)
        
        if not all_access_points:
            return None
        
        # Track which points are in the routing tree
        tree_points: Set[Point3D] = set()
        
        # Start from first pin's first access point
        start = net.pins[0].access_points[0]
        tree_points.add(start)
        
        # Route to each subsequent pin
        for pin_idx in range(1, len(net.pins)):
            pin = net.pins[pin_idx]
            target_accesses = set(pin.access_points)
            
            # Find path from tree to this pin
            path = self._find_path(tree_points, target_accesses)
            
            if path is None:
                # Failed to route this pin
                return None
            
            # Add path to tree
            for point in path:
                tree_points.add(point)
            
            # Convert path to segments
            self._path_to_segments(path, route)
        
        # Update demand for routed segments
        self._update_demand(route)
        
        return route
    
    def _find_path(self, sources: Set[Point3D], targets: Set[Point3D]) -> Optional[List[Point3D]]:
        """
        Find shortest path from any source to any target using A*.
        """
        # Priority queue: (f_score, counter, point)
        counter = 0
        pq = []
        
        # Initialize with all source points
        g_score = {}
        came_from = {}
        
        for source in sources:
            g_score[source] = 0
            f = self._heuristic(source, targets)
            heapq.heappush(pq, (f, counter, source))
            counter += 1
        
        closed = set()
        
        while pq:
            _, _, current = heapq.heappop(pq)
            
            if current in closed:
                continue
            closed.add(current)
            
            # Check if reached target
            if current in targets:
                # Reconstruct path
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path
            
            # Explore neighbors
            for neighbor, edge_cost, _ in self.get_neighbors(current):
                if neighbor in closed:
                    continue
                
                tentative_g = g_score[current] + edge_cost
                
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + self._heuristic(neighbor, targets)
                    heapq.heappush(pq, (f, counter, neighbor))
                    counter += 1
        
        return None  # No path found
    
    def _path_to_segments(self, path: List[Point3D], route: NetRoute):
        """
        Convert a path of points to routing segments.
        Merges consecutive same-direction moves into single segments.
        """
        if len(path) < 2:
            return
        
        i = 0
        while i < len(path) - 1:
            start = path[i]
            end = path[i + 1]
            
            # Determine segment type
            if start.z != end.z:
                # Via segment - extend through consecutive via moves
                j = i + 1
                while j < len(path) - 1:
                    next_pt = path[j + 1]
                    if path[j].x == next_pt.x and path[j].y == next_pt.y and path[j].z != next_pt.z:
                        j += 1
                    else:
                        break
                
                end = path[j]
                zl, zh = min(start.z, end.z), max(start.z, end.z)
                route.add_segment(start.x, start.y, zl, start.x, start.y, zh)
                i = j
                
            elif start.y == end.y:
                # Horizontal segment
                j = i + 1
                while j < len(path) - 1:
                    next_pt = path[j + 1]
                    if path[j].y == next_pt.y and path[j].z == next_pt.z and path[j].z == start.z:
                        j += 1
                    else:
                        break
                
                end = path[j]
                xl, xh = min(start.x, end.x), max(start.x, end.x)
                if xl != xh:
                    route.add_segment(xl, start.y, start.z, xh, start.y, start.z)
                i = j
                
            else:
                # Vertical segment
                j = i + 1
                while j < len(path) - 1:
                    next_pt = path[j + 1]
                    if path[j].x == next_pt.x and path[j].z == next_pt.z and path[j].z == start.z:
                        j += 1
                    else:
                        break
                
                end = path[j]
                yl, yh = min(start.y, end.y), max(start.y, end.y)
                if yl != yh:
                    route.add_segment(start.x, yl, start.z, start.x, yh, start.z)
                i = j
            
            i += 1
    
    def _update_demand(self, route: NetRoute):
        """
        Update demand grid for a routed net.
        """
        for seg in route.segments:
            if seg.is_via():
                # Via doesn't consume horizontal/vertical capacity
                pass
            elif seg.is_horizontal():
                for x in range(seg.xl, seg.xh):
                    self.grid.demand[seg.zl, x, seg.yl] += 1
            elif seg.is_vertical():
                for y in range(seg.yl, seg.yh):
                    self.grid.demand[seg.zl, seg.xl, y] += 1
    
    def reset_demand(self):
        """Reset demand to zero."""
        self.grid.demand.fill(0)


def compute_net_features(net: Net, grid: GridGraph) -> NetFeatures:
    """
    Compute features for a net that can be used by the heuristic function.
    """
    net.compute_bbox()
    
    # Find min/max layers from access points
    min_layer = float('inf')
    max_layer = float('-inf')
    for pin in net.pins:
        for access in pin.access_points:
            min_layer = min(min_layer, access.z)
            max_layer = max(max_layer, access.z)
    
    if min_layer == float('inf'):
        min_layer = 0
        max_layer = 0
    
    return NetFeatures(
        net_idx=net.idx,
        hpwl=net.bbox.hpwl(),
        num_pins=len(net.pins),
        bbox_width=net.bbox.width(),
        bbox_height=net.bbox.height(),
        min_layer=int(min_layer),
        max_layer=int(max_layer)
    )


def route_all_nets(
    grid: GridGraph,
    nets: List[Net],
    priority_func: callable,
    congestion_weight: float = 1.0
) -> Tuple[RoutingSolution, int]:
    """
    Route all nets using the provided priority function to determine order.
    
    Args:
        grid: The routing grid
        nets: List of nets to route
        priority_func: Function that takes (net_features_dict, congestion_map) -> priority_score
        congestion_weight: Weight for congestion in routing cost
        
    Returns:
        Tuple of (RoutingSolution, num_failed_nets)
    """
    router = MazeRouter(grid, congestion_weight)
    solution = RoutingSolution()
    
    # Compute features for all nets
    net_features = [compute_net_features(net, grid) for net in nets]
    
    # Create congestion map (normalized demand/capacity)
    congestion_map = np.zeros((grid.num_layers, grid.num_gridx, grid.num_gridy), dtype=np.float32)
    for z in range(grid.num_layers):
        if grid.is_routing_layer(z):
            for x in range(grid.num_gridx):
                for y in range(grid.num_gridy):
                    cap = grid.get_capacity(x, y, z)
                    if cap > 0:
                        congestion_map[z, x, y] = grid.demand[z, x, y] / cap
    
    # Determine routing order using priority function
    priorities = []
    for i, features in enumerate(net_features):
        try:
            priority = priority_func(features.to_dict(), congestion_map)
        except Exception:
            priority = -features.hpwl  # Default fallback
        priorities.append((priority, i))
    
    # Sort by priority (higher priority first)
    priorities.sort(key=lambda x: -x[0])
    
    # Route nets in order
    num_failed = 0
    for _, net_idx in priorities:
        net = nets[net_idx]
        route = router.route_net(net)
        
        if route is not None:
            solution.net_routes.append(route)
        else:
            # Create empty route for failed net
            solution.net_routes.append(NetRoute(net.name))
            num_failed += 1
        
        # Update congestion map
        for z in range(grid.num_layers):
            if grid.is_routing_layer(z):
                for x in range(grid.num_gridx):
                    for y in range(grid.num_gridy):
                        cap = grid.get_capacity(x, y, z)
                        if cap > 0:
                            congestion_map[z, x, y] = grid.demand[z, x, y] / cap
    
    return solution, num_failed
