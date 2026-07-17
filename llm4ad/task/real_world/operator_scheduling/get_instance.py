# Module Name: get_instance
# Description: Load operator scheduling instances from files
#
# ------------------------------- Copyright --------------------------------
# Based on the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
# --------------------------------------------------------------------------

from __future__ import annotations
import os
import glob
from pathlib import Path
from typing import List, Tuple, Optional
from .parser import parse_json
from .data_structures import SchedulingProblem


class GetData:
    """
    Data loader for operator scheduling instances.
    Loads JSON files from a directory or HuggingFace dataset.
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
            data_dir: Directory containing JSON files
            file_paths: List of file paths (from HuggingFace dataset)
            max_instances: Maximum number of instances to load
        """
        self.data_dir = data_dir
        self.file_paths = file_paths
        self.max_instances = max_instances
        
    def generate_instances(self) -> List[Tuple[str, SchedulingProblem]]:
        """
        Load all instances.
        
        Returns:
            List of (instance_name, SchedulingProblem) tuples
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
    
    def _load_from_file_paths(self) -> List[Tuple[str, SchedulingProblem]]:
        """Load instances from a list of file paths."""
        instances = []
        
        # Filter to only JSON files
        json_files = [f for f in self.file_paths if f.endswith('.json')]
        
        for json_file in sorted(json_files):
            base_name = Path(json_file).stem
            try:
                problem = parse_json(json_file)
                instances.append((base_name, problem))
            except Exception as e:
                print(f"Warning: Failed to load instance {base_name}: {e}")
        
        return instances
    
    def _load_from_directory(self) -> List[Tuple[str, SchedulingProblem]]:
        """Load instances from a directory."""
        # Find all JSON files
        json_files = glob.glob(os.path.join(self.data_dir, "**/*.json"), recursive=True)
        
        instances = []
        for json_file in sorted(json_files):
            base_name = Path(json_file).stem
            try:
                problem = parse_json(json_file)
                instances.append((base_name, problem))
            except Exception as e:
                print(f"Warning: Failed to load instance {base_name}: {e}")
        
        return instances


def download_from_huggingface(
    repo_id: str = "heurigen/heurigen-data",
    problem_name: str = "operator_scheduling",
    split: str = "train",
    cache_dir: Optional[str] = None
) -> List[str]:
    """
    Download operator scheduling data from HuggingFace.
    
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
            pattern = os.path.join(local_dir, problem_name, "demo", "*.json")
        else:
            pattern = os.path.join(local_dir, problem_name, "eval", "*.json")
        
        files = glob.glob(pattern)
        return sorted(files)
        
    except ImportError:
        raise ImportError("Please install huggingface_hub: pip install huggingface_hub")