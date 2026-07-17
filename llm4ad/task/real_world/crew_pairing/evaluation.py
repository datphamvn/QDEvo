# Module Name: CrewPairingEvaluation
# Last Revision: 2025/12/21
# Description: Evaluates constructive heuristic for Airline Crew-Pairing Problem (CPP).
#              IMPROVED VERSION with better information abstraction and clearer semantics.
#              This module is compatible with the LLM4AD framework.

from __future__ import annotations
import time
from pathlib import Path
from typing import Any, List, Tuple, Set
import numpy as np
from llm4ad.base import Evaluation
from .get_instance import GetData, Instance, FlightLeg
from .template import template_program, task_description

_DATA_DIR = Path(__file__).resolve().parent / "data"

__all__ = ['CrewPairingEvaluation']

# Legality constants
MAX_DUTY_HOURS = 14.0
MAX_BLOCK_HOURS = 10.0
MAX_LEGS_PER_DUTY = 6
MIN_REST_HOURS = 9.0
MAX_SIT_HOURS = 12.0
BASE = "NKX"
POS_FEE = 10_000.0


class CrewPairingEvaluation(Evaluation):
    """Evaluator for airline crew-pairing problem with improved interface."""
    
    def __init__(self,
                 instance_files: List[str] | str = None,
                 timeout_seconds: int = 60,
                 **kwargs):
        """
        Args:
            instance_files: Path(s) to CSV instance file(s). If None, uses default.
            timeout_seconds: Maximum time allowed for evaluation.
        """
        super().__init__(
            template_program=template_program,
            task_description=task_description,
            use_numba_accelerate=False,
            timeout_seconds=timeout_seconds
        )
        
        # Use default instance if none provided
        if instance_files is None:
            instance_files = [
                str(_DATA_DIR / "eval/DataA_chunk15_id1.csv"),
                # str(_DATA_DIR / "eval/DataB_chunk5_id1.csv"),
                # str(_DATA_DIR / "eval/DataB_chunk5_id2.csv"),
                # str(_DATA_DIR / "eval/DataB_chunk5_id3.csv"),
                # str(_DATA_DIR / "eval/DataB_chunk5_id4.csv"),
                # str(_DATA_DIR / "eval/DataB_chunk5_id5.csv"),
                # str(_DATA_DIR / "eval/DataB_chunk5_id6.csv"),
                # str(_DATA_DIR / "eval/DataB_chunk15_id1.csv"),
                # str(_DATA_DIR / "eval/DataB_chunk15_id2.csv"),
            ]
        
        getData = GetData(instance_files)
        self._instances = getData.generate_instances()
    
    def evaluate_program(self, program_str: str, callable_func: callable) -> Any | None:
        """Evaluate the provided function."""
        return self.evaluate(callable_func)
    
    def _hours(self, td_seconds: float) -> float:
        """Convert seconds to hours."""
        return td_seconds / 3600.0
    
    def _can_add_leg_to_pairing(self, pairing: List[FlightLeg], next_leg: FlightLeg) -> Tuple[bool, float, float, int]:
        """
        Check if adding next_leg to pairing is legal.
        
        Returns:
            (is_legal, duty_hours_after, block_hours_after, num_legs_after)
        """
        if len(pairing) == 0:
            return True, 0.0, 0.0, 0
        
        last_leg = pairing[-1]
        
        # Check basic connectivity
        if last_leg.arr_stn != next_leg.dep_stn:
            return False, 0.0, 0.0, 0
        
        # Check sit time
        sit_hours = self._hours((next_leg.dep_dt - last_leg.arr_dt).total_seconds())
        if sit_hours < 0 or sit_hours > MAX_SIT_HOURS:
            return False, 0.0, 0.0, 0
        
        # Determine if this starts a new duty period
        rest_hours = self._hours((next_leg.dep_dt - last_leg.arr_dt).total_seconds())
        starts_new_duty = rest_hours >= MIN_REST_HOURS
        
        if starts_new_duty:
            # New duty period - just check this single leg
            duty_hours = self._hours((next_leg.arr_dt - next_leg.dep_dt).total_seconds())
            block_hours = duty_hours
            num_legs = 1
            return True, duty_hours, block_hours, num_legs
        
        # Continue current duty - need to find where current duty starts
        current_duty_legs = [last_leg]
        for i in range(len(pairing) - 2, -1, -1):
            rest_to_next = self._hours(
                (pairing[i + 1].dep_dt - pairing[i].arr_dt).total_seconds()
            )
            if rest_to_next >= MIN_REST_HOURS:
                break
            current_duty_legs.insert(0, pairing[i])
        
        # Add the new leg to current duty
        test_duty = current_duty_legs + [next_leg]
        
        # Check constraints
        if len(test_duty) > MAX_LEGS_PER_DUTY:
            return False, 0.0, 0.0, 0
        
        duty_hours = self._hours(
            (test_duty[-1].arr_dt - test_duty[0].dep_dt).total_seconds()
        )
        if duty_hours > MAX_DUTY_HOURS:
            return False, 0.0, 0.0, 0
        
        block_hours = sum(
            self._hours((leg.arr_dt - leg.dep_dt).total_seconds())
            for leg in test_duty
        )
        if block_hours > MAX_BLOCK_HOURS:
            return False, 0.0, 0.0, 0
        
        return True, duty_hours, block_hours, len(test_duty)
    
    def _compute_leg_features(self, 
                             leg: FlightLeg,
                             current_pairing: List[FlightLeg],
                             instance: Instance) -> np.ndarray:
        """
        Compute feature vector for a leg.
        
        Returns array: [block_hours, starts_at_base, connects_to_current, 
                       duty_if_added, block_if_added, num_legs_if_added, positioning_cost]
        """
        block_hours = self._hours((leg.arr_dt - leg.dep_dt).total_seconds())
        starts_at_base = 1.0 if leg.dep_stn == BASE else 0.0
        
        if len(current_pairing) == 0:
            # Starting new pairing
            connects_to_current = 1.0  # Always "connects" when starting fresh
            duty_if_added = block_hours
            block_if_added = block_hours
            num_legs_if_added = 1.0
            positioning_cost = 0.0 if leg.dep_stn == BASE else POS_FEE
        else:
            # Adding to existing pairing
            last_leg = current_pairing[-1]
            connects_to_current = 1.0 if last_leg.arr_stn == leg.dep_stn else 0.0
            
            # Check if can legally add
            can_add, duty_hrs, block_hrs, num_legs = self._can_add_leg_to_pairing(
                current_pairing, leg
            )
            
            if can_add:
                duty_if_added = duty_hrs
                block_if_added = block_hrs
                num_legs_if_added = float(num_legs)
            else:
                # Mark as infeasible with large values
                duty_if_added = 999.0
                block_if_added = 999.0
                num_legs_if_added = 999.0
            
            positioning_cost = 0.0  # No additional positioning for continuing pairing
        
        return np.array([
            block_hours,
            starts_at_base,
            connects_to_current,
            duty_if_added,
            block_if_added,
            num_legs_if_added,
            positioning_cost
        ])
    
    def _calculate_pairing_cost(self, pairing: List[FlightLeg],
                               duty_rate: float, block_rate: float) -> float:
        """Calculate cost of a single pairing."""
        if len(pairing) == 0:
            return 0.0
        
        # Calculate duty hours (sum of duty segment spans)
        duty_hours = 0.0
        duty_start_idx = 0
        
        while duty_start_idx < len(pairing):
            duty_end_idx = duty_start_idx
            while duty_end_idx + 1 < len(pairing):
                rest_hours = self._hours(
                    (pairing[duty_end_idx + 1].dep_dt - pairing[duty_end_idx].arr_dt).total_seconds()
                )
                if rest_hours >= MIN_REST_HOURS:
                    break
                duty_end_idx += 1
            
            duty_segment = pairing[duty_start_idx:duty_end_idx + 1]
            duty_hours += self._hours(
                (duty_segment[-1].arr_dt - duty_segment[0].dep_dt).total_seconds()
            )
            duty_start_idx = duty_end_idx + 1
        
        # Calculate block hours
        block_hours = sum(
            self._hours((leg.arr_dt - leg.dep_dt).total_seconds())
            for leg in pairing
        )
        
        # Positioning fee
        pos_fee = POS_FEE if pairing[0].dep_stn != BASE else 0.0
        
        return duty_hours * duty_rate + block_hours * block_rate + pos_fee
    
    def evaluate(self, select_next_leg: callable) -> np.ndarray | None:
        """
        Evaluate the constructive heuristic across all instances.
        
        Args:
            select_next_leg: Function that selects next leg or closes pairing
        
        Returns:
            Array of [-average_cost, -average_runtime] or None if invalid
        """
        total_cost = 0.0
        total_eval_time = 0.0
        n_instances = len(self._instances)
        
        for inst_idx, instance in enumerate(self._instances):
            start_time = time.time()
            
            # Build leg objects map
            leg_objects = [instance.legs[tok] for tok in instance.leg_tokens]
            
            # Track coverage
            uncovered: Set[int] = set(range(len(leg_objects)))
            all_pairings: List[List[FlightLeg]] = []
            current_pairing: List[FlightLeg] = []
            current_pairing_indices: List[int] = []
            
            max_iterations = len(leg_objects) * 10  # Safety limit
            iteration = 0
            
            while uncovered and iteration < max_iterations:
                iteration += 1
                
                # Get uncovered legs as array
                uncovered_array = np.array(sorted(uncovered), dtype=int)
                
                # Compute feasible legs (that can be legally added to current pairing)
                feasible_indices = []
                leg_features_list = []
                
                for unc_idx, global_idx in enumerate(uncovered_array):
                    leg = leg_objects[global_idx]
                    
                    # Compute features
                    features = self._compute_leg_features(leg, current_pairing, instance)
                    
                    # Check if feasible
                    if len(current_pairing) == 0:
                        # Starting new pairing - all uncovered legs are feasible
                        feasible_indices.append(unc_idx)
                        leg_features_list.append(features)
                    else:
                        # Check if can add to current pairing
                        can_add, _, _, _ = self._can_add_leg_to_pairing(current_pairing, leg)
                        if can_add:
                            feasible_indices.append(unc_idx)
                            leg_features_list.append(features)
                
                feasible_array = np.array(feasible_indices, dtype=int)
                
                # Prepare leg features for all uncovered legs (not just feasible)
                all_leg_features = np.array([
                    self._compute_leg_features(leg_objects[global_idx], current_pairing, instance)
                    for global_idx in uncovered_array
                ])
                
                try:
                    # Call user's function
                    decision = select_next_leg(
                        current_pairing_indices.copy(),
                        uncovered_array,
                        feasible_array,
                        all_leg_features
                    )
                    
                    if not isinstance(decision, (int, np.integer)):
                        print(f"Invalid return type: {type(decision)}")
                        return None
                    
                    decision = int(decision)
                    
                    if decision == -1:
                        # Close current pairing
                        if current_pairing:
                            all_pairings.append(current_pairing)
                            current_pairing = []
                            current_pairing_indices = []
                        
                        # Start new pairing with best uncovered leg (greedy fallback)
                        if uncovered:
                            # Pick earliest uncovered leg from base if possible
                            base_legs = [idx for idx in uncovered if leg_objects[idx].dep_stn == BASE]
                            if base_legs:
                                next_idx = min(base_legs, key=lambda i: leg_objects[i].dep_dt)
                            else:
                                next_idx = min(uncovered, key=lambda i: leg_objects[i].dep_dt)
                            
                            current_pairing = [leg_objects[next_idx]]
                            current_pairing_indices = [next_idx]
                            uncovered.remove(next_idx)
                        
                    elif 0 <= decision < len(feasible_array):
                        # Add feasible leg to current pairing
                        unc_idx = feasible_array[decision]
                        global_idx = uncovered_array[unc_idx]
                        
                        current_pairing.append(leg_objects[global_idx])
                        current_pairing_indices.append(global_idx)
                        uncovered.remove(global_idx)
                        
                    else:
                        # Invalid decision - close pairing and continue
                        print(f"Invalid decision {decision} (feasible range: [0, {len(feasible_array)}) or -1)")
                        if current_pairing:
                            all_pairings.append(current_pairing)
                            current_pairing = []
                            current_pairing_indices = []
                
                except Exception as e:
                    print(f"Error calling select_next_leg: {e}")
                    return None
            
            # Add final pairing
            if current_pairing:
                all_pairings.append(current_pairing)
            
            # Check if all legs covered
            if uncovered:
                print(f"Failed to cover all legs: {len(uncovered)} remaining")
                return None
            
            # Calculate total cost
            inst_cost = sum(
                self._calculate_pairing_cost(p, instance.duty_cost_per_hour,
                                            instance.paring_cost_per_hour)
                for p in all_pairings
            )
            
            eval_time = time.time() - start_time
            total_cost += inst_cost
            total_eval_time += eval_time
        
        avg_cost = total_cost / n_instances
        avg_time = total_eval_time / n_instances
        
        # Return negative values (framework minimizes)
        return np.array([-avg_cost, -avg_time])


if __name__ == '__main__':
    """Test the evaluation."""
    def simple_heuristic(current_pairing, uncovered_legs, feasible_legs, leg_features):
        """Simple greedy: pick first feasible leg, close when none available."""
        if len(feasible_legs) == 0:
            return -1  # Close pairing
        
        # Pick feasible leg that minimizes block hours (simple greedy)
        best_idx = 0
        best_block = float('inf')
        for i in range(len(feasible_legs)):
            unc_idx = feasible_legs[i]
            block_hrs = leg_features[unc_idx][0]
            if block_hrs < best_block:
                best_block = block_hrs
                best_idx = i
        
        return best_idx
    
    # Test with a sample instance
    evaluator = CrewPairingEvaluation(
        instance_files=["path/to/your/instance.csv"],
        timeout_seconds=60
    )
    result = evaluator.evaluate_program('_', simple_heuristic)
    print(f"Result: {result}")