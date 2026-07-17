# Module Name: parser
# Description: Parse .cap and .net files for Global Routing problem
#
# ------------------------------- Copyright --------------------------------
# Based on the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
# --------------------------------------------------------------------------

from __future__ import annotations
import re
import numpy as np
from typing import List, Tuple
from .data_structures import (
    GridGraph, LayerInfo, Direction, Net, Pin, Point3D
)


def parse_cap_file(filepath: str) -> GridGraph:
    """
    Parse a .cap routing resource file.
    
    Args:
        filepath: Path to the .cap file
        
    Returns:
        GridGraph object with all routing resources
    """
    with open(filepath, 'r') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    
    idx = 0
    
    # Line 1: nLayers xSize ySize
    parts = lines[idx].split()
    num_layers = int(parts[0])
    num_gridx = int(parts[1])
    num_gridy = int(parts[2])
    idx += 1
    
    # Line 2: UnitLengthWireCost UnitViaCost OFWeight[0] ... OFWeight[nLayers-1]
    parts = lines[idx].split()
    unit_length_cost = float(parts[0])
    unit_via_cost = float(parts[1])
    overflow_weights = [float(parts[2 + z]) for z in range(num_layers)]
    idx += 1
    
    # Line 3: HorizontalGCellEdgeLengths (xSize-1 values)
    parts = lines[idx].split()
    x_edge_lengths = [int(p) for p in parts]
    # Compute cumulative coordinates
    x_coords = [0]
    for length in x_edge_lengths:
        x_coords.append(x_coords[-1] + length)
    idx += 1
    
    # Line 4: VerticalGCellEdgeLengths (ySize-1 values)
    parts = lines[idx].split()
    y_edge_lengths = [int(p) for p in parts]
    y_coords = [0]
    for length in y_edge_lengths:
        y_coords.append(y_coords[-1] + length)
    idx += 1
    
    # Create grid graph
    grid = GridGraph(
        num_layers=num_layers,
        num_gridx=num_gridx,
        num_gridy=num_gridy,
        unit_length_cost=unit_length_cost,
        unit_via_cost=unit_via_cost,
        overflow_weights=overflow_weights,
        x_coords=x_coords,
        y_coords=y_coords
    )
    
    # Parse layer information
    for z in range(num_layers):
        # Layer header: layerName layerDirection layerMinLength
        parts = lines[idx].split()
        layer_name = parts[0]
        direction_val = int(parts[1])
        min_length = float(parts[2])
        idx += 1
        
        if direction_val == 0:
            direction = Direction.HORIZONTAL
        elif direction_val == 1:
            direction = Direction.VERTICAL
        else:
            direction = Direction.NONE
        
        # Capacity grid (ySize lines, each with xSize values)
        capacity = np.zeros((num_gridx, num_gridy), dtype=np.float32)
        for y in range(num_gridy):
            parts = lines[idx].split()
            for x in range(num_gridx):
                capacity[x, y] = float(parts[x])
            idx += 1
        
        layer_info = LayerInfo(
            name=layer_name,
            direction=direction if z != 0 else Direction.NONE,  # Layer 0 is not routable
            min_length=min_length,
            capacity=capacity
        )
        grid.layers.append(layer_info)
    
    grid.init_demand()
    return grid


def parse_net_file(filepath: str) -> List[Net]:
    """
    Parse a .net file containing net information.
    
    Args:
        filepath: Path to the .net file
        
    Returns:
        List of Net objects
    """
    nets = []
    
    with open(filepath, 'r') as f:
        content = f.read()
    
    # Remove comments
    lines = []
    for line in content.split('\n'):
        # Remove inline comments
        if '#' in line:
            line = line[:line.index('#')]
        line = line.strip()
        if line:
            lines.append(line)
    
    idx = 0
    net_idx = 0
    
    while idx < len(lines):
        line = lines[idx]
        
        # Check if this is a net name (not starting with special chars)
        if not line.startswith('(') and not line.startswith('['):
            net_name = line.strip()
            net = Net(name=net_name, idx=net_idx)
            net_idx += 1
            idx += 1
            
            # Expect opening parenthesis
            if idx < len(lines) and lines[idx] == '(':
                idx += 1
            
            # Parse pins until closing parenthesis
            while idx < len(lines) and lines[idx] != ')':
                pin_line = lines[idx]
                
                if pin_line.startswith('['):
                    pin = net.add_pin()
                    
                    # Extract access points: [(z, x, y), (z, x, y), ...]
                    # Remove brackets and parse tuples
                    pin_line = pin_line.strip('[]')
                    
                    # Find all (z, x, y) tuples
                    tuples = re.findall(r'\((\d+),\s*(\d+),\s*(\d+)\)', pin_line)
                    for t in tuples:
                        z, x, y = int(t[0]), int(t[1]), int(t[2])
                        pin.add_access(x, y, z)
                        net.bbox.update(x, y)
                
                idx += 1
            
            # Skip closing parenthesis
            if idx < len(lines) and lines[idx] == ')':
                idx += 1
            
            net.compute_bbox()
            nets.append(net)
        else:
            idx += 1
    
    return nets


def load_instance(cap_file: str, net_file: str) -> Tuple[GridGraph, List[Net]]:
    """
    Load a complete global routing instance.
    
    Args:
        cap_file: Path to the .cap file
        net_file: Path to the .net file
        
    Returns:
        Tuple of (GridGraph, List[Net])
    """
    grid = parse_cap_file(cap_file)
    nets = parse_net_file(net_file)
    return grid, nets
