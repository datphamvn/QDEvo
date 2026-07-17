# Module Name: get_instance
# Description: Load global routing instances from files
#
# ------------------------------- Copyright --------------------------------
# Based on the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
# --------------------------------------------------------------------------

from __future__ import annotations
import os
import glob
from pathlib import Path
from typing import List, Tuple, Optional
from .parser import load_instance
from .data_structures import GridGraph, Net


class GetData:
    """
    Data loader for global routing instances.
    Loads .cap and .net file pairs from a directory or HuggingFace dataset.
    """
    
    def __init__(
        self,
        data_dir: Optional[str] = None,
        file_paths: Optional[List[str]] = None,
        max_instances: Optional[int] = None
    ):
        """
        Initialize the data loader.
        
        Args:
            data_dir: Directory containing .cap and .net files
            file_paths: List of file paths (from HuggingFace dataset)
            max_instances: Maximum number of instances to load
        """
        self.data_dir = data_dir
        self.file_paths = file_paths
        self.max_instances = max_instances
        
    def generate_instances(self) -> List[Tuple[str, GridGraph, List[Net]]]:
        """
        Load all instances.
        
        Returns:
            List of (instance_name, GridGraph, List[Net]) tuples
        """
        instances = []
        
        if self.file_paths is not None:
            # Load from file paths (HuggingFace dataset format)
            instances = self._load_from_file_paths()
        elif self.data_dir is not None:
            # Load from directory
            instances = self._load_from_directory()
        
        if self.max_instances is not None:
            instances = instances[:self.max_instances]
        
        return instances
    
    def _load_from_file_paths(self) -> List[Tuple[str, GridGraph, List[Net]]]:
        """Load instances from a list of file paths."""
        # Group files by base name
        file_groups = {}
        for file_path in self.file_paths:
            base_name = Path(file_path).stem
            if base_name not in file_groups:
                file_groups[base_name] = {}
            
            if file_path.endswith('.cap'):
                file_groups[base_name]['cap'] = file_path
            elif file_path.endswith('.net'):
                file_groups[base_name]['net'] = file_path
        
        instances = []
        for base_name, files in sorted(file_groups.items()):
            if 'cap' in files and 'net' in files:
                try:
                    grid, nets = load_instance(files['cap'], files['net'])
                    instances.append((base_name, grid, nets))
                except Exception as e:
                    print(f"Warning: Failed to load instance {base_name}: {e}")
        
        return instances
    
    def _load_from_directory(self) -> List[Tuple[str, GridGraph, List[Net]]]:
        """Load instances from a directory."""
        # Find all .cap files
        cap_files = glob.glob(os.path.join(self.data_dir, "**/*.cap"), recursive=True)
        
        instances = []
        for cap_file in sorted(cap_files):
            base_name = Path(cap_file).stem
            net_file = cap_file.replace('.cap', '.net')
            
            if os.path.exists(net_file):
                try:
                    grid, nets = load_instance(cap_file, net_file)
                    instances.append((base_name, grid, nets))
                except Exception as e:
                    print(f"Warning: Failed to load instance {base_name}: {e}")
        
        return instances


def download_from_huggingface(
    repo_id: str = "heurigen/heurigen-data",
    problem_name: str = "global_routing",
    split: str = "train",
    cache_dir: Optional[str] = None
) -> List[str]:
    """
    Download global routing data from HuggingFace.
    
    Args:
        repo_id: HuggingFace repository ID
        problem_name: Name of the problem (folder in repo)
        split: Which split to download ('train' for demo, 'test' for eval)
        cache_dir: Local cache directory
        
    Returns:
        List of downloaded file paths
    """
    try:
        from huggingface_hub import snapshot_download
        
        # Download the dataset
        local_dir = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision="main",
            allow_patterns=[f"{problem_name}/**"],
            local_dir=cache_dir
        )
        
        # Get files for the requested split
        if split == "train":
            pattern = os.path.join(local_dir, problem_name, "demo", "*")
        else:
            pattern = os.path.join(local_dir, problem_name, "eval", "*")
        
        files = glob.glob(pattern)
        return [f for f in files if os.path.isfile(f)]
        
    except ImportError:
        raise ImportError("Please install huggingface_hub: pip install huggingface_hub")
