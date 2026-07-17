#!/usr/bin/env python3
"""
Test script for GlobalRoutingEvaluation module.
Demonstrates how to use with HuggingFace dataset.
"""

import os
import sys
import numpy as np


def test_with_huggingface():
    """Test loading data from HuggingFace."""
    try:
        from datasets import load_dataset
        from huggingface_hub import login
        
        # Check for token
        token = os.getenv("HUGGINGFACE_TOKEN")
        if token:
            login(token=token)
        
        # Load dataset
        print("Loading dataset from HuggingFace...")
        dataset = load_dataset(
            "heurigen/heurigen-data",
            name="global_routing",
            trust_remote_code=True
        )
        
        # Get file paths
        train_files = dataset["train"]["file_path"]
        test_files = dataset["test"]["file_path"]
        
        print(f"Found {len(train_files)} training files")
        print(f"Found {len(test_files)} test files")
        
        return train_files, test_files
        
    except ImportError:
        print("HuggingFace packages not installed. Install with:")
        print("  pip install datasets huggingface_hub")
        return None, None
    except Exception as e:
        print(f"Error loading from HuggingFace: {e}")
        return None, None


def test_evaluator(file_paths=None, data_dir=None):
    """Test the evaluator with a simple priority function."""
    from global_routing import GlobalRoutingEvaluation
    
    # Example priority function
    def compute_net_priority(net_features: dict, congestion_map: np.ndarray) -> float:
        """
        Simple baseline: route smaller nets first.
        """
        hpwl = net_features['hpwl']
        num_pins = net_features['num_pins']
        
        # Prioritize smaller nets, but give bonus to multi-pin nets
        priority = -hpwl + num_pins * 5
        
        return priority
    
    # Another example with congestion awareness
    def congestion_aware_priority(net_features: dict, congestion_map: np.ndarray) -> float:
        """
        Congestion-aware: consider both net size and current congestion.
        """
        hpwl = net_features['hpwl']
        num_pins = net_features['num_pins']
        bbox_width = net_features['bbox_width']
        bbox_height = net_features['bbox_height']
        
        # Basic size factor (smaller is better)
        size_factor = -hpwl
        
        # Pin factor (more pins = more important)
        pin_factor = num_pins * 10
        
        # Aspect ratio factor (square nets are easier)
        if max(bbox_width, bbox_height) > 0:
            aspect_ratio = min(bbox_width, bbox_height) / max(bbox_width, bbox_height)
        else:
            aspect_ratio = 1.0
        aspect_factor = aspect_ratio * 5
        
        # Global congestion factor
        avg_congestion = np.mean(congestion_map[congestion_map > 0]) if np.any(congestion_map > 0) else 0
        congestion_factor = -avg_congestion * 10
        
        priority = size_factor + pin_factor + aspect_factor + congestion_factor
        
        return priority
    
    try:
        print("\nInitializing evaluator...")
        evaluator = GlobalRoutingEvaluation(
            timeout_seconds=300,
            n_instance=2,  # Start with just 2 instances for testing
            file_paths=file_paths,
            data_dir=data_dir,
            congestion_weight=1.0
        )
        
        print("\n--- Testing Simple Priority Function ---")
        result = evaluator.evaluate(compute_net_priority)
        if result is not None:
            print(f"Result: cost={-result[0]:.4f}, runtime={-result[1]:.4f}s")
        else:
            print("Evaluation failed")
        
        print("\n--- Testing Congestion-Aware Priority Function ---")
        result = evaluator.evaluate(congestion_aware_priority)
        if result is not None:
            print(f"Result: cost={-result[0]:.4f}, runtime={-result[1]:.4f}s")
        else:
            print("Evaluation failed")
        
        # Test single instance with details
        print("\n--- Single Instance Details ---")
        result = evaluator.evaluate_single_instance(compute_net_priority, 0)
        if result:
            cost, runtime, breakdown = result
            print(f"Instance: {breakdown.get('instance_name', 'unknown')}")
            print(f"  Num nets: {breakdown.get('num_nets', 'N/A')}")
            print(f"  Total cost: {cost:.4f}")
            print(f"  Wirelength cost: {breakdown.get('wirelength_cost', 0):.4f}")
            print(f"  Via cost: {breakdown.get('via_cost', 0):.4f}")
            print(f"  Overflow cost: {breakdown.get('overflow_cost', 0):.4f}")
            print(f"  Open nets: {breakdown.get('open_nets', 0)}")
            print(f"  Runtime: {runtime:.4f}s")
        
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("=" * 60)
    print("Global Routing Evaluation Test")
    print("=" * 60)
    
    # Try to load from HuggingFace
    train_files, test_files = test_with_huggingface()
    
    if train_files:
        print("\n--- Testing with HuggingFace data ---")
        success = test_evaluator(file_paths=train_files[:10])  # Use first 10 files
    elif len(sys.argv) > 1:
        print(f"\n--- Testing with local data: {sys.argv[1]} ---")
        success = test_evaluator(data_dir=sys.argv[1])
    else:
        print("\nNo data available. Please either:")
        print("1. Set HUGGINGFACE_TOKEN environment variable")
        print("2. Provide a local data directory as argument")
        print("\nUsage: python test_global_routing.py [data_directory]")
        return
    
    if success:
        print("\n" + "=" * 60)
        print("Test completed successfully!")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("Test failed!")
        print("=" * 60)


if __name__ == "__main__":
    main()
