# Global Routing Evaluation Module for LLM4AD

This module provides a Global Routing evaluator compatible with the LLM4AD framework. It evaluates heuristic functions that determine the order in which nets should be routed in VLSI global routing.

## Overview

Global routing is a critical step in VLSI physical design where we determine approximate paths for interconnecting signal nets across a chip layout. The routing order significantly impacts solution quality because:
- Nets routed earlier have more available resources
- Later nets may face congestion from previously routed nets
- Poor ordering can lead to unroutable nets or excessive detours

This module uses a **constructive approach** where the LLM-evolved heuristic determines the priority of each net for routing.

## Module Structure

```
global_routing/
├── __init__.py           # Module exports
├── evaluation.py         # Main GlobalRoutingEvaluation class
├── template.py           # Template program and task description
├── get_instance.py       # Data loading utilities
├── parser.py             # .cap and .net file parsers
├── router.py             # A* maze router implementation
├── cost_calculator.py    # Routing cost computation
├── data_structures.py    # Net, GridGraph, etc. data classes
└── test_global_routing.py # Test script
```

## Installation

1. Install the LLM4AD framework:
```bash
pip install llm4ad
```

2. For HuggingFace data loading:
```bash
pip install datasets huggingface_hub
```

3. Copy this `global_routing` folder to your `llm4ad/task/optimization/` directory.

## Usage

### Basic Usage

```python
from global_routing import GlobalRoutingEvaluation
import numpy as np

# Define your priority function
def compute_net_priority(net_features: dict, congestion_map: np.ndarray) -> float:
    """
    Compute priority score for a net. Higher = route earlier.
    """
    hpwl = net_features['hpwl']
    num_pins = net_features['num_pins']
    
    # Example: smaller nets with more pins have higher priority
    priority = -hpwl + num_pins * 10
    return priority

# Initialize evaluator with local data
evaluator = GlobalRoutingEvaluation(
    data_dir="/path/to/data",
    timeout_seconds=300
)

# Evaluate
result = evaluator.evaluate(compute_net_priority)
print(f"Cost: {-result[0]:.4f}, Runtime: {-result[1]:.4f}s")
```

### Using HuggingFace Data

```python
from datasets import load_dataset
from global_routing import GlobalRoutingEvaluation

# Load dataset
dataset = load_dataset("heurigen/heurigen-data", name="global_routing", trust_remote_code=True)
train_files = dataset["train"]["file_path"]

# Initialize evaluator
evaluator = GlobalRoutingEvaluation(
    file_paths=train_files,
    timeout_seconds=300
)
```

## Heuristic Function Interface

The heuristic function must have this signature:

```python
def compute_net_priority(net_features: dict, congestion_map: np.ndarray) -> float:
    """
    Args:
        net_features: Dictionary containing:
            - 'net_idx': int, index of the net
            - 'hpwl': int, half-perimeter wire length
            - 'num_pins': int, number of pins
            - 'bbox_width': int, bounding box width
            - 'bbox_height': int, bounding box height  
            - 'min_layer': int, minimum layer of pins
            - 'max_layer': int, maximum layer of pins
            
        congestion_map: 3D numpy array (layers, gridx, gridy)
            containing current congestion ratio at each gcell.
    
    Returns:
        float: Priority score (higher = route this net earlier)
    """
    pass
```

## Evaluation Return Format

The evaluator returns a numpy array of shape (2,):
- `result[0]`: Negated total cost (for maximization)
- `result[1]`: Negated average runtime per instance

Example interpretation:
```python
result = evaluator.evaluate(my_priority_func)
actual_cost = -result[0]      # Lower is better
actual_runtime = -result[1]   # Lower is better
```

## Cost Function

The routing cost is computed as:
```
S = C_wire × TotalWL + C_via × ViaCount + Score_overflow
```

Where:
- `C_wire`: Unit wirelength cost
- `TotalWL`: Sum of all wire lengths
- `C_via`: Unit via cost
- `ViaCount`: Total number of layer changes
- `Score_overflow`: Exponential penalty for congestion

## Data Format

### .cap file (Routing Resources)
Contains grid dimensions, cost parameters, and per-layer capacity information.

### .net file (Net Information)
Contains net names and pin access points.

See the problem README for detailed format specifications.

## Running Tests

```bash
# With HuggingFace data (requires token)
export HUGGINGFACE_TOKEN=your_token
python -m global_routing.test_global_routing

# With local data
python -m global_routing.test_global_routing /path/to/data
```

## Integration with LLM4AD

To use with the LLM4AD evolution framework:

```python
from llm4ad.method import funsearch
from global_routing import GlobalRoutingEvaluation

# Create evaluator
evaluator = GlobalRoutingEvaluation(
    data_dir="/path/to/data",
    timeout_seconds=300
)

# Run evolution
funsearch(evaluator, ...)
```

## Limitations

1. **Router Simplicity**: Uses a simple A* maze router. State-of-the-art routers use more sophisticated techniques.

2. **Performance**: Pure Python implementation may be slower than C++ for large instances.

3. **Approximations**: Some aspects of the cost calculation may differ slightly from the original C++ evaluator.

## References

- HeuriGen Benchmark: https://github.com/heurigen/heurigen-data
- LLM4AD Framework: https://github.com/Optima-CityU/llm4ad
- Global Routing Survey: "Global Routing Revisited" (ISPD 2018)

## License

This module is designed for research purposes under the LLM4AD framework license.
