"""Instance loader for E-Graph Extraction Problem."""
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set
from collections import defaultdict
import numpy as np


@dataclass
class ENode:
    """A single e-node in the e-graph."""
    node_id: str
    op: str
    cost: float
    eclass: str
    children: List[str]  # List of e-class IDs (not node IDs)
    
    def to_array(self) -> np.ndarray:
        """Convert to numpy array for efficient processing."""
        return np.array([
            self.cost,
            len(self.children),
            hash(self.eclass) % 10000
        ])


@dataclass
class Instance:
    """Parsed e-graph instance."""
    nodes: Dict[str, ENode]  # node_id -> ENode
    root_eclasses: Set[str]  # Root e-class IDs
    eclass_to_nodes: Dict[str, List[str]]  # e-class -> list of node IDs
    node_ids: List[str]  # All node IDs in order
    
    def get_child_eclasses(self, node_id: str) -> Set[str]:
        """Get child e-classes of a node."""
        if node_id not in self.nodes:
            return set()
        return set(self.nodes[node_id].children)


class GetData:
    """Load e-graph extraction instances from JSON files."""
    
    def __init__(self, instance_files: List[str] | str):
        """
        Args:
            instance_files: Path(s) to JSON instance file(s)
        """
        if isinstance(instance_files, str):
            instance_files = [instance_files]
        self.instance_files = instance_files
    
    def _read_instance(self, file_path: str) -> Instance:
        """Read a single JSON instance file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Instance file not found: {path}")
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Validate required fields
        if 'nodes' not in data or 'root_eclasses' not in data:
            raise ValueError("JSON must contain 'nodes' and 'root_eclasses'")
        
        # Parse nodes
        nodes: Dict[str, ENode] = {}
        for node_id, node_data in data['nodes'].items():
            # Normalize children to e-class IDs
            # Children can be: node IDs like "1__0" or e-class IDs like "5.0" or "5"
            raw_children = node_data.get('children', [])
            normalized_children = []
            for child in raw_children:
                child_str = str(child)
                # Case 1: Node ID format like "1__0" -> extract e-class "1"
                if '__' in child_str:
                    eclass_id = child_str.split('__')[0]
                    normalized_children.append(eclass_id)
                # Case 2: E-class format with .0 suffix like "5.0" -> "5"
                elif child_str.endswith('.0'):
                    normalized_children.append(child_str[:-2])
                # Case 3: Plain e-class ID
                else:
                    normalized_children.append(child_str)
            
            nodes[node_id] = ENode(
                node_id=node_id,
                op=node_data.get('op', ''),
                cost=float(node_data['cost']),
                eclass=node_data['eclass'],
                children=normalized_children
            )
        
        # Build e-class to nodes mapping
        eclass_to_nodes: Dict[str, List[str]] = defaultdict(list)
        for node_id, node in nodes.items():
            eclass_to_nodes[node.eclass].append(node_id)
        
        # Get root e-classes
        root_eclasses = set(data['root_eclasses'])
        
        # Get all node IDs in a consistent order
        node_ids = sorted(nodes.keys())
        
        return Instance(
            nodes=nodes,
            root_eclasses=root_eclasses,
            eclass_to_nodes=dict(eclass_to_nodes),
            node_ids=node_ids
        )
    
    def generate_instances(self) -> List[Instance]:
        """Load all instances."""
        return [self._read_instance(f) for f in self.instance_files]