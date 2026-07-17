# Module Name: data_structures
# Description: Data structures for Global Routing problem
#
# ------------------------------- Copyright --------------------------------
# Based on the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
# --------------------------------------------------------------------------

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
import numpy as np
from enum import Enum


class Direction(Enum):
    HORIZONTAL = 0
    VERTICAL = 1
    NONE = -1


@dataclass
class Point3D:
    """3D point representing a location in the grid (x, y, layer)."""
    x: int
    y: int
    z: int  # layer
    
    def __hash__(self):
        return hash((self.x, self.y, self.z))
    
    def __eq__(self, other):
        if not isinstance(other, Point3D):
            return False
        return self.x == other.x and self.y == other.y and self.z == other.z


@dataclass
class BoundingBox:
    """Bounding box for a net."""
    x_min: int = float('inf')
    y_min: int = float('inf')
    x_max: int = float('-inf')
    y_max: int = float('-inf')
    
    def update(self, x: int, y: int):
        self.x_min = min(self.x_min, x)
        self.y_min = min(self.y_min, y)
        self.x_max = max(self.x_max, x)
        self.y_max = max(self.y_max, y)
    
    def hpwl(self) -> int:
        """Half-perimeter wire length."""
        if self.x_min == float('inf'):
            return 0
        return (self.x_max - self.x_min) + (self.y_max - self.y_min)
    
    def width(self) -> int:
        return max(0, self.x_max - self.x_min)
    
    def height(self) -> int:
        return max(0, self.y_max - self.y_min)


@dataclass
class Pin:
    """A pin with multiple possible access points."""
    access_points: List[Point3D] = field(default_factory=list)
    
    def add_access(self, x: int, y: int, z: int):
        self.access_points.append(Point3D(x, y, z))


@dataclass
class Net:
    """A net connecting multiple pins."""
    name: str
    idx: int = 0
    pins: List[Pin] = field(default_factory=list)
    bbox: BoundingBox = field(default_factory=BoundingBox)
    
    def add_pin(self) -> Pin:
        pin = Pin()
        self.pins.append(pin)
        return pin
    
    def compute_bbox(self):
        """Compute bounding box from all pin access points."""
        self.bbox = BoundingBox()
        for pin in self.pins:
            for access in pin.access_points:
                self.bbox.update(access.x, access.y)


@dataclass
class LayerInfo:
    """Information about a routing layer."""
    name: str
    direction: Direction
    min_length: float
    capacity: np.ndarray  # 2D array [x][y]


@dataclass
class GridGraph:
    """3D grid graph for global routing."""
    num_layers: int
    num_gridx: int
    num_gridy: int
    
    unit_length_cost: float = 0.0
    unit_via_cost: float = 0.0
    overflow_weights: List[float] = field(default_factory=list)
    
    x_coords: List[int] = field(default_factory=list)  # x edge lengths
    y_coords: List[int] = field(default_factory=list)  # y edge lengths
    
    layers: List[LayerInfo] = field(default_factory=list)
    
    # Runtime state: demand per edge
    demand: np.ndarray = None  # 3D array [z][x][y]
    
    def init_demand(self):
        """Initialize demand array to zeros."""
        self.demand = np.zeros((self.num_layers, self.num_gridx, self.num_gridy), dtype=np.float32)
    
    def get_capacity(self, x: int, y: int, z: int) -> float:
        """Get capacity at a gcell."""
        if z >= len(self.layers) or z < 0:
            return 0.0
        layer = self.layers[z]
        if layer.direction == Direction.NONE:
            return 0.0
        if x >= self.num_gridx or y >= self.num_gridy:
            return 0.0
        return layer.capacity[x, y]
    
    def get_direction(self, z: int) -> Direction:
        """Get preferred direction for a layer."""
        if z >= len(self.layers) or z < 0:
            return Direction.NONE
        return self.layers[z].direction
    
    def is_routing_layer(self, z: int) -> bool:
        """Check if layer is a routing layer."""
        return self.get_direction(z) != Direction.NONE
    
    def cell_width(self, x: int) -> int:
        """Get width of gcell at x."""
        if x >= len(self.x_coords) - 1:
            return 0
        return self.x_coords[x + 1] - self.x_coords[x]
    
    def cell_height(self, y: int) -> int:
        """Get height of gcell at y."""
        if y >= len(self.y_coords) - 1:
            return 0
        return self.y_coords[y + 1] - self.y_coords[y]


@dataclass
class Segment:
    """A routing segment (wire or via stack)."""
    xl: int
    yl: int
    zl: int
    xh: int
    yh: int
    zh: int
    
    def is_via(self) -> bool:
        return self.zl != self.zh
    
    def is_horizontal(self) -> bool:
        return self.zl == self.zh and self.yl == self.yh and self.xl < self.xh
    
    def is_vertical(self) -> bool:
        return self.zl == self.zh and self.xl == self.xh and self.yl < self.yh
    
    def to_string(self) -> str:
        return f"{self.xl} {self.yl} {self.zl} {self.xh} {self.yh} {self.zh}"


@dataclass
class NetRoute:
    """Routing solution for a single net."""
    net_name: str
    segments: List[Segment] = field(default_factory=list)
    
    def add_segment(self, xl: int, yl: int, zl: int, xh: int, yh: int, zh: int):
        self.segments.append(Segment(xl, yl, zl, xh, yh, zh))


@dataclass
class RoutingSolution:
    """Complete routing solution for all nets."""
    net_routes: List[NetRoute] = field(default_factory=list)
    
    def add_net_route(self, net_name: str) -> NetRoute:
        route = NetRoute(net_name)
        self.net_routes.append(route)
        return route


@dataclass
class NetFeatures:
    """Features of a net for the heuristic function."""
    net_idx: int
    hpwl: int
    num_pins: int
    bbox_width: int
    bbox_height: int
    min_layer: int
    max_layer: int
    
    def to_dict(self) -> Dict:
        return {
            'net_idx': self.net_idx,
            'hpwl': self.hpwl,
            'num_pins': self.num_pins,
            'bbox_width': self.bbox_width,
            'bbox_height': self.bbox_height,
            'min_layer': self.min_layer,
            'max_layer': self.max_layer
        }
