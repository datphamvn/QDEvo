"""Template for crew pairing constructive heuristic - IMPROVED VERSION."""

template_program = '''
import numpy as np
from typing import List

def select_next_leg(
    current_pairing: List[int],
    uncovered_legs: np.ndarray,
    feasible_legs: np.ndarray,
    leg_features: np.ndarray
) -> int:
    """
    Design a novel algorithm to select the next leg for the current pairing.
    
    Args:
        current_pairing: List of indices of legs already in current pairing (in order).
                        Empty list [] means starting a new pairing.
        uncovered_legs: Array of indices of legs not yet assigned (global indices).
        feasible_legs: Array of indices (into uncovered_legs) that can be LEGALLY added 
                      to current pairing without violating constraints.
                      These legs connect to the last leg and respect duty limits.
        leg_features: 2D array where each row contains features for an uncovered leg:
                     [block_hours, starts_at_base, connects_to_current, duty_if_added, 
                      block_if_added, num_legs_if_added, positioning_cost]
    
    Returns:
        - Index into feasible_legs array [0, len(feasible_legs)-1] to add that leg
        - -1 to close current pairing and start a new one
        
    Strategy Tips:
        - If current_pairing is empty, you're starting fresh (prefer base starts to avoid $10k fee)
        - feasible_legs are PRE-FILTERED for legality - all choices are valid
        - Use leg_features to make smart decisions (minimize cost, maximize utilization)
        - Closing early wastes capacity, but extending too long risks infeasibility
    """
    # Simple baseline: if we can add legs, pick first feasible one; otherwise close
    if len(feasible_legs) == 0:
        return -1  # Close pairing
    
    return 0  # Add first feasible leg
'''

task_description = """
The Airline Crew-Pairing Problem involves building sequences of flight legs (pairings) that cover all scheduled flights while minimizing cost and respecting crew duty regulations.

**Problem Details:**
- Each flight leg must be covered by exactly one pairing
- Pairings must respect duty time limits (max 14h duty, 10h flight time per duty period)
- Minimum 9h rest required between duty periods
- Maximum 6 legs per duty period
- Cost = duty_hours × $duty_rate + flight_hours × $flight_rate + positioning_fee
- Positioning fee: $10,000 if pairing doesn't start at base (NKX)

**Your Task:**
Design a constructive heuristic that builds pairings step-by-step. At each step:
1. You see the current pairing state and remaining uncovered legs
2. You see which legs are FEASIBLE to add (pre-checked for constraints)
3. You decide: add a feasible leg, or close pairing and start new one

**Key Trade-offs:**
- **Starting at base** vs **starting elsewhere**: $10k penalty for non-base starts
- **Long pairings** vs **short pairings**: Better utilization vs constraint risk
- **Greedy local decisions** vs **looking ahead**: Immediate fit vs future connectivity

**What Makes This Hard:**
- Cannot backtrack once a pairing is closed
- Must balance cost minimization with feasibility
- Network effects: current decisions affect future options

Help me design a novel algorithm that makes smart decisions at each step to minimize total cost across all pairings.
"""