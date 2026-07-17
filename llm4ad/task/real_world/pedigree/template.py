template_program = '''
import numpy as np
from typing import List, Dict, FrozenSet

def select_genotype(ind_id: int,
                    candidate_genotypes: List[Dict],
                    assigned_genotypes: Dict[int, FrozenSet[int]],
                    problem_info: Dict) -> int:
    """
    Design a novel algorithm to select a genotype for an individual in a pedigree.
    
    This function is called during a topological traversal of the pedigree,
    processing founders first, then their children. For each individual, select one
    genotype that minimizes conflicts while satisfying Mendelian inheritance constraints.
    
    Args:
        ind_id: ID of the current individual being processed.
        candidate_genotypes: List of candidate genotype dictionaries, each containing:
            - 'domain_id': 0-indexed domain ID for this genotype
            - 'genotype': frozenset of alleles (e.g., frozenset({1,3}))
            - 'matches_observation': True if genotype matches observed data
            - 'observation_cost': 0 if matches, 1 if doesn't match (soft constraint)
            - 'is_mendelian_feasible': True if consistent with already-assigned parents
            - 'father_assigned': True if father has been assigned a genotype
            - 'mother_assigned': True if mother has been assigned a genotype
        assigned_genotypes: Dict mapping individual ID to assigned genotype (frozenset)
        problem_info: Dictionary containing problem information:
            - 'n_alleles': Total number of alleles in the domain
            - 'n_individuals': Total number of individuals
            - 'n_processed': Number of individuals already processed
            - 'father_id': Father's ID (0 if unknown/not in pedigree)
            - 'mother_id': Mother's ID (0 if unknown/not in pedigree)
            - 'is_genotyped': True if individual has observed genotype
            - 'observed_genotype': Observed genotype frozenset (or None if untyped)
    
    Returns:
        The domain_id of the selected genotype (must be from candidate_genotypes
        and should be mendelian_feasible to ensure a valid solution).
    
    Note:
        - Lower total observation_cost is better (minimize errors)
        - Only mendelian_feasible genotypes guarantee valid solutions
        - If no mendelian_feasible genotype exists, the solution is infeasible
    """
    # Filter to only Mendelian-feasible candidates
    feasible = [c for c in candidate_genotypes if c['is_mendelian_feasible']]
    
    if feasible:
        # Prefer genotypes that match observation (cost=0)
        matching = [c for c in feasible if c['matches_observation']]
        if matching:
            # Select first matching genotype
            return matching[0]['domain_id']
        else:
            # No matching feasible genotype - select first feasible
            return feasible[0]['domain_id']
    else:
        # No feasible genotype - this leads to infeasible solution
        # Select one with minimum observation cost anyway
        best = min(candidate_genotypes, key=lambda c: c['observation_cost'])
        return best['domain_id']
'''

task_description = """Given a pedigree with observed genotype data, assign genotypes to all individuals \
to minimize observation conflicts while satisfying Mendelian inheritance constraints.

Each individual has:
- A genotype domain (all possible allele pairs from observed alleles)
- Optional observed genotype data (may be fully typed, partially typed, or untyped)
- Parent-child relationships that must satisfy Mendelian inheritance

Constraints:
- HARD: If both parents assigned, child must inherit one allele from each (ternary Mendelian)
- HARD: If one parent assigned, child must share at least one allele (binary Mendelian)
- SOFT: Assigned genotype should match observed genotype (cost=1 per mismatch)

The task uses a constructive approach: process individuals in topological order (founders first, \
then children) and assign genotypes incrementally. Design a novel heuristic that minimizes \
total observation conflicts while ensuring all Mendelian constraints are satisfied."""