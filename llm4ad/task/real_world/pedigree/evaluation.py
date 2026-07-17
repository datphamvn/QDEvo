# Module Name: PedigreeEvaluation
# Description: Evaluates constructive heuristics for Pedigree (Mendelian error detection) problem.
#              Given a pedigree with observed genotype data, assign genotypes to all individuals
#              to minimize observation conflicts while satisfying Mendelian inheritance constraints.
#
# Parameters:
#    - timeout_seconds: Maximum allowed time for evaluation: int (default: 30)
#    - data_path: Path to data folder: str (default: 'data/pedigree')
#    - split: Which data split to use: str (default: 'demo')
#    - instance_names: List of specific instances to evaluate (default: None = all)

from __future__ import annotations
import time
from typing import Any, Dict, List, Tuple, Optional, FrozenSet
import numpy as np

from llm4ad.base import Evaluation
from .get_instance import GetData, PedigreeProblem, Individual
from .utils import get_allele_maps_0_indexed, check_mendelian_ternary, check_mendelian_binary
from .template import template_program, task_description

__all__ = ['PedigreeEvaluation']


class PedigreeEvaluation(Evaluation):
    """Evaluator for Pedigree problem using constructive heuristics."""
    
    def __init__(self,
                 timeout_seconds: int = 30,
                 data_path: str = 'data/pedigree',
                 split: str = 'demo',
                 instance_names: List[str] = None,
                 **kwargs):
        """
        Initialize the Pedigree evaluator.
        
        Args:
            timeout_seconds: Maximum time allowed for evaluation
            data_path: Path to the data folder containing problem instances
            split: Which split to use ('demo' for training, 'eval' for testing)
            instance_names: List of specific instance names to evaluate (without .pre).
                           If None, all instances in the split are used.
        """
        super().__init__(
            template_program=template_program,
            task_description=task_description,
            use_numba_accelerate=False,
            timeout_seconds=timeout_seconds
        )
        
        self.data_path = data_path
        self.split = split
        
        # Load instances
        getData = GetData(data_path, split)
        all_instances = getData.load_instances()
        
        # Filter instances if specific names provided
        if instance_names is not None:
            self._datasets = {
                name: data for name, data in all_instances.items() 
                if name in instance_names
            }
            missing = set(instance_names) - set(self._datasets.keys())
            if missing:
                import warnings
                warnings.warn(f"Instances not found: {missing}")
        else:
            self._datasets = all_instances
        
        self.n_instance = len(self._datasets)
    
    def evaluate_program(self, program_str: str, callable_func: callable) -> Any | None:
        """Evaluate a program by calling the evaluate method with the callable."""
        return self.evaluate(callable_func)
    
    def build_domain(self, problem: PedigreeProblem) -> Tuple[Dict[int, FrozenSet[int]], Dict[FrozenSet[int], int]]:
        """
        Build genotype domain maps for the problem.
        
        Returns:
            Tuple of (id_to_genotype, genotype_to_id) maps
        """
        return get_allele_maps_0_indexed(problem.n_alleles)
    
    def check_feasibility(self,
                          genotype: FrozenSet[int],
                          individual: Individual,
                          problem: PedigreeProblem,
                          assigned_genotypes: Dict[int, FrozenSet[int]]) -> bool:
        """
        Check if assigning this genotype to individual is Mendelian-feasible.
        
        Args:
            genotype: Candidate genotype
            individual: The individual to assign
            problem: The problem instance
            assigned_genotypes: Already assigned genotypes
            
        Returns:
            True if Mendelian-feasible, False otherwise
        """
        father_id = individual.father_id
        mother_id = individual.mother_id
        
        father_in_data = father_id != 0 and father_id in problem.individuals
        mother_in_data = mother_id != 0 and mother_id in problem.individuals
        
        father_assigned = father_in_data and father_id in assigned_genotypes
        mother_assigned = mother_in_data and mother_id in assigned_genotypes
        
        if father_assigned and mother_assigned:
            # Ternary constraint: check full Mendelian inheritance
            father_geno = assigned_genotypes[father_id]
            mother_geno = assigned_genotypes[mother_id]
            return check_mendelian_ternary(genotype, father_geno, mother_geno)
        
        elif father_assigned:
            # Binary constraint: must share allele with father
            father_geno = assigned_genotypes[father_id]
            return check_mendelian_binary(genotype, father_geno)
        
        elif mother_assigned:
            # Binary constraint: must share allele with mother
            mother_geno = assigned_genotypes[mother_id]
            return check_mendelian_binary(genotype, mother_geno)
        
        else:
            # No assigned parents yet - any genotype is potentially feasible
            return True
    
    def construct_solution(self,
                          problem: PedigreeProblem,
                          heuristic: callable) -> Tuple[Optional[Dict[int, int]], float]:
        """
        Construct a solution using the heuristic function.
        
        Args:
            problem: The problem instance
            heuristic: The heuristic function to select genotypes
            
        Returns:
            Tuple of (assignment_dict or None, construction_time)
            assignment_dict maps individual_id to domain_id
        """
        # Build domain
        id_to_genotype, genotype_to_id = self.build_domain(problem)
        domain_size = len(id_to_genotype)
        
        # Get processing order
        processing_order = problem.get_topological_order()
        
        # Track assignments
        assigned_genotypes: Dict[int, FrozenSet[int]] = {}  # ind_id -> genotype
        assigned_domain_ids: Dict[int, int] = {}  # ind_id -> domain_id
        
        start_time = time.time()
        
        for processed_count, ind_id in enumerate(processing_order):
            individual = problem.individuals[ind_id]
            
            # Build candidate genotypes
            candidates = []
            for domain_id in range(domain_size):
                genotype = id_to_genotype[domain_id]
                
                # Check if matches observation
                matches_obs = True
                obs_cost = 0
                if individual.is_genotyped:
                    if genotype != individual.observed_genotype:
                        matches_obs = False
                        obs_cost = 1
                
                # Check Mendelian feasibility
                is_feasible = self.check_feasibility(
                    genotype, individual, problem, assigned_genotypes
                )
                
                # Check if parents are assigned
                father_in_data = individual.father_id != 0 and individual.father_id in problem.individuals
                mother_in_data = individual.mother_id != 0 and individual.mother_id in problem.individuals
                
                candidates.append({
                    'domain_id': domain_id,
                    'genotype': genotype,
                    'matches_observation': matches_obs,
                    'observation_cost': obs_cost,
                    'is_mendelian_feasible': is_feasible,
                    'father_assigned': father_in_data and individual.father_id in assigned_genotypes,
                    'mother_assigned': mother_in_data and individual.mother_id in assigned_genotypes
                })
            
            # Prepare problem info
            problem_info = {
                'n_alleles': problem.n_alleles,
                'n_individuals': len(problem.individuals),
                'n_processed': processed_count,
                'father_id': individual.father_id,
                'mother_id': individual.mother_id,
                'is_genotyped': individual.is_genotyped,
                'observed_genotype': individual.observed_genotype
            }
            
            # Call heuristic
            try:
                chosen_domain_id = heuristic(
                    ind_id,
                    candidates,
                    dict(assigned_genotypes),  # Copy
                    problem_info
                )
            except Exception:
                return None, time.time() - start_time
            
            # Validate choice
            if not (0 <= chosen_domain_id < domain_size):
                return None, time.time() - start_time
            
            # Update assignments
            chosen_genotype = id_to_genotype[chosen_domain_id]
            assigned_genotypes[ind_id] = chosen_genotype
            assigned_domain_ids[ind_id] = chosen_domain_id
        
        elapsed = time.time() - start_time
        return assigned_domain_ids, elapsed
    
    def verify_solution(self, 
                        problem: PedigreeProblem,
                        assignment: Dict[int, int]) -> Tuple[bool, str]:
        """
        Verify that a solution satisfies all Mendelian constraints.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        id_to_genotype, _ = self.build_domain(problem)
        
        # Convert domain IDs to genotypes
        genotypes: Dict[int, FrozenSet[int]] = {}
        for ind_id, domain_id in assignment.items():
            if domain_id not in id_to_genotype:
                return False, f"Invalid domain_id {domain_id} for individual {ind_id}"
            genotypes[ind_id] = id_to_genotype[domain_id]
        
        # Check Mendelian constraints for each individual
        for ind_id in problem.individual_ids:
            if ind_id not in genotypes:
                return False, f"Missing assignment for individual {ind_id}"
            
            individual = problem.individuals[ind_id]
            child_geno = genotypes[ind_id]
            
            father_id = individual.father_id
            mother_id = individual.mother_id
            
            father_in_data = father_id != 0 and father_id in problem.individuals
            mother_in_data = mother_id != 0 and mother_id in problem.individuals
            
            if father_in_data and mother_in_data:
                # Ternary check
                father_geno = genotypes[father_id]
                mother_geno = genotypes[mother_id]
                if not check_mendelian_ternary(child_geno, father_geno, mother_geno):
                    return False, f"Mendelian violation: child {ind_id} not consistent with parents {father_id}, {mother_id}"
            
            elif father_in_data:
                # Binary check with father
                father_geno = genotypes[father_id]
                if not check_mendelian_binary(child_geno, father_geno):
                    return False, f"Mendelian violation: child {ind_id} shares no allele with father {father_id}"
            
            elif mother_in_data:
                # Binary check with mother
                mother_geno = genotypes[mother_id]
                if not check_mendelian_binary(child_geno, mother_geno):
                    return False, f"Mendelian violation: child {ind_id} shares no allele with mother {mother_id}"
        
        return True, ""
    
    def calculate_cost(self, problem: PedigreeProblem, assignment: Dict[int, int]) -> int:
        """
        Calculate the total cost (number of observation mismatches).
        """
        id_to_genotype, _ = self.build_domain(problem)
        total_cost = 0
        
        for ind_id in problem.individual_ids:
            individual = problem.individuals[ind_id]
            
            if individual.is_genotyped:
                assigned_geno = id_to_genotype[assignment[ind_id]]
                if assigned_geno != individual.observed_genotype:
                    total_cost += 1
        
        return total_cost
    
    def evaluate(self, heuristic: callable) -> np.ndarray | None:
        """
        Evaluate the heuristic function on all instances.
        
        Args:
            heuristic: The select_genotype heuristic function
            
        Returns:
            numpy array of [-average_cost, -average_runtime] or None if evaluation fails
        """
        total_cost = 0
        total_time = 0.0
        n_valid = 0
        
        for instance_name, problem in self._datasets.items():
            # Construct solution using the heuristic
            assignment, elapsed = self.construct_solution(problem, heuristic)
            
            if assignment is None:
                # Heuristic failed to construct a solution
                return None
            
            # Verify the solution
            is_valid, error_msg = self.verify_solution(problem, assignment)
            
            if not is_valid:
                # Solution doesn't satisfy Mendelian constraints
                return None
            
            # Calculate cost
            cost = self.calculate_cost(problem, assignment)
            
            total_cost += cost
            total_time += elapsed
            n_valid += 1
        
        if n_valid == 0:
            return None
        
        avg_cost = total_cost / n_valid
        avg_time = total_time / n_valid
        
        # Return negative values because the framework maximizes
        # but we want to minimize cost and runtime
        return np.array([-avg_cost, -avg_time])


if __name__ == '__main__':
    # Test the evaluator with the default heuristic
    def select_genotype(ind_id: int,
                        candidate_genotypes: list,
                        assigned_genotypes: dict,
                        problem_info: dict) -> int:
        """Simple greedy: prefer matching, feasible genotypes."""
        feasible = [c for c in candidate_genotypes if c['is_mendelian_feasible']]
        
        if feasible:
            matching = [c for c in feasible if c['matches_observation']]
            if matching:
                return matching[0]['domain_id']
            return feasible[0]['domain_id']
        
        # No feasible - just pick first
        return candidate_genotypes[0]['domain_id']
    
    try:
        evaluator = PedigreeEvaluation(
            data_path='data/pedigree',
            split='demo'
        )
        result = evaluator.evaluate_program('_', select_genotype)
        if result is not None:
            print(f"Evaluation result: cost={-result[0]:.2f}, time={-result[1]:.6f}s")
        else:
            print("Evaluation failed")
    except FileNotFoundError as e:
        print(f"Data not found: {e}")
        print("Please download the data from HuggingFace first.")