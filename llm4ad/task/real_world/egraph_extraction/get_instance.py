"""
Data loader for E-Graph Extraction instances.
Loads instances from local data folder (downloaded from HuggingFace).
"""

import os
import json
from typing import Dict, List, Tuple, Set
from pathlib import Path


class GetData:
    """Load e-graph instances from local data directory."""
    
    def __init__(self, data_path: str = 'data/egraph_extraction', split: str = 'demo'):
        """
        Initialize the data loader.
        
        Args:
            data_path: Path to the egraph_extraction data folder
            split: Which split to load ('demo' for training, 'eval' for testing)
        """
        self.data_path = Path(data_path)
        self.split = split
        
    def load_instances(self) -> Dict[str, Tuple[Dict, List[str]]]:
        """
        Load all instances from the specified split.
        
        Returns:
            Dictionary mapping instance name to (nodes_dict, root_eclasses_list)
        """
        instances = {}
        split_path = self.data_path / self.split
        
        if not split_path.exists():
            raise FileNotFoundError(f"Data path not found: {split_path}")
        
        for json_file in sorted(split_path.glob('*.json')):
            instance_name = json_file.stem
            nodes, root_eclasses = self.load_graph(str(json_file))
            instances[instance_name] = (nodes, root_eclasses)
        
        return instances
    
    def load_graph(self, path: str) -> Tuple[Dict[str, dict], List[str]]:
        """
        Load a single e-graph from a JSON file.
        
        Args:
            path: Path to the JSON file
            
        Returns:
            Tuple of (nodes_dict, root_eclasses_list)
        """
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        try:
            nodes = data['nodes']
            root_eclasses = data['root_eclasses']
            return nodes, list(root_eclasses)
        except (KeyError, TypeError) as e:
            raise ValueError(f"JSON must contain 'nodes' and 'root_eclasses': {e}")
    
    def get_instance_names(self) -> List[str]:
        """Get list of all instance names in the split."""
        split_path = self.data_path / self.split
        if not split_path.exists():
            return []
        return [f.stem for f in sorted(split_path.glob('*.json'))]


def build_graph_structures(nodes: Dict[str, dict]) -> Tuple[Dict[str, List[str]], Dict[str, Set[str]]]:
    """
    Build helper data structures for the e-graph.
    
    Args:
        nodes: Dictionary of node_id -> node_info
        
    Returns:
        Tuple of:
        - eclass_to_nodes: Dict mapping e-class ID to sorted list of node IDs
        - node_to_child_eclasses: Dict mapping node ID to set of child e-class IDs
    """
    from collections import defaultdict
    
    eclass_to_nodes: Dict[str, List[str]] = defaultdict(list)
    node_to_child_eclasses: Dict[str, Set[str]] = {}
    
    for node_id in sorted(nodes.keys()):  # Sorted for determinism
        node_info = nodes[node_id]
        # Map e-class to its nodes
        eclass_to_nodes[node_info['eclass']].append(node_id)
        
        # Map node to its child e-classes
        child_eclasses = set()
        for child_node_id in node_info.get('children', []):
            if child_node_id in nodes:
                child_eclasses.add(nodes[child_node_id]['eclass'])
        node_to_child_eclasses[node_id] = child_eclasses
    
    # Sort node lists within each eclass for determinism
    result_eclass_to_nodes = {k: sorted(v) for k, v in eclass_to_nodes.items()}
    
    return result_eclass_to_nodes, node_to_child_eclasses


if __name__ == '__main__':
    # Test the data loader
    loader = GetData('data/egraph_extraction', split='demo')
    try:
        instances = loader.load_instances()
        print(f"Loaded {len(instances)} instances:")
        for name, (nodes, roots) in instances.items():
            print(f"  {name}: {len(nodes)} nodes, {len(roots)} root(s)")
    except FileNotFoundError as e:
        print(f"Data not found: {e}")
        print("Please download the data from HuggingFace first.")