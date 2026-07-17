"""
Verifier for Pedigree solutions.

Checks that all Mendelian inheritance constraints are satisfied:
1. Ternary: If both parents known, child must inherit one allele from each
2. Binary: If one parent known, child must share at least one allele
"""

from __future__ import annotations
from typing import List, Tuple, Dict, FrozenSet

try:
    from .get_instance import load_pedigree, PedigreeProblem
    from .utils import get_allele_maps_0_indexed, check_mendelian_ternary, check_mendelian_binary
except ImportError:
    from get_instance import load_pedigree, PedigreeProblem
    from utils import get_allele_maps_0_indexed, check_mendelian_ternary, check_mendelian_binary


def load_solution(filename: str) -> List[int]:
    """Load solution from output file (space-separated domain IDs)."""
    with open(filename, 'r') as f:
        line = f.readline().strip()
        if not line:
            return []
        return [int(x) for x in line.split()]


def verify(input_file: str, output_file: str) -> Tuple[bool, str]:
    """
    Verify a solution against the pedigree constraints.
    
    Args:
        input_file: Path to the .pre file
        output_file: Path to the solution file
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    # Load problem
    problem = load_pedigree(input_file)
    
    # Load solution
    solution_ids = load_solution(output_file)
    
    # Check solution length
    sorted_ind_ids = sorted(problem.individual_ids)
    if len(solution_ids) != len(sorted_ind_ids):
        return False, f"Solution length {len(solution_ids)} != number of individuals {len(sorted_ind_ids)}"
    
    # Build domain maps
    id_to_genotype, _ = get_allele_maps_0_indexed(problem.n_alleles)
    
    # Check that all domain IDs are valid and build assignment
    max_domain_id = max(solution_ids) if solution_ids else -1
    
    # Recompute n_alleles if needed
    if max_domain_id >= len(id_to_genotype):
        # Need more alleles
        n = 1
        while n * (n + 1) // 2 <= max_domain_id:
            n += 1
        id_to_genotype, _ = get_allele_maps_0_indexed(max(n, problem.n_alleles))
    
    # Map individuals to genotypes
    genotypes: Dict[int, FrozenSet[int]] = {}
    for i, ind_id in enumerate(sorted_ind_ids):
        domain_id = solution_ids[i]
        if domain_id < 0:
            return False, f"Invalid domain_id {domain_id} (negative)"
        if domain_id not in id_to_genotype:
            return False, f"Invalid domain_id {domain_id} for individual {ind_id}"
        genotypes[ind_id] = id_to_genotype[domain_id]
    
    # Check Mendelian constraints
    for ind_id in sorted_ind_ids:
        individual = problem.individuals[ind_id]
        child_geno = genotypes[ind_id]
        
        father_id = individual.father_id
        mother_id = individual.mother_id
        
        father_in_data = father_id != 0 and father_id in problem.individuals
        mother_in_data = mother_id != 0 and mother_id in problem.individuals
        
        if father_in_data and mother_in_data:
            father_geno = genotypes[father_id]
            mother_geno = genotypes[mother_id]
            if not check_mendelian_ternary(child_geno, father_geno, mother_geno):
                return False, f"Mendelian violation (ternary): child {ind_id}"
        
        elif father_in_data:
            father_geno = genotypes[father_id]
            if not check_mendelian_binary(child_geno, father_geno):
                return False, f"Mendelian violation (binary): child {ind_id} with father {father_id}"
        
        elif mother_in_data:
            mother_geno = genotypes[mother_id]
            if not check_mendelian_binary(child_geno, mother_geno):
                return False, f"Mendelian violation (binary): child {ind_id} with mother {mother_id}"
    
    return True, "All Mendelian constraints satisfied"


def verify_from_data(problem: PedigreeProblem, 
                     assignment: Dict[int, int]) -> Tuple[bool, str]:
    """
    Verify a solution using in-memory data structures.
    """
    # Build domain
    max_domain_id = max(assignment.values()) if assignment else -1
    n_alleles = problem.n_alleles
    
    # Compute required alleles
    if max_domain_id >= 0:
        n = 1
        while n * (n + 1) // 2 <= max_domain_id:
            n += 1
        n_alleles = max(n, n_alleles)
    
    id_to_genotype, _ = get_allele_maps_0_indexed(n_alleles)
    
    # Check all individuals have assignments
    for ind_id in problem.individual_ids:
        if ind_id not in assignment:
            return False, f"Missing assignment for individual {ind_id}"
    
    # Convert to genotypes
    genotypes: Dict[int, FrozenSet[int]] = {}
    for ind_id, domain_id in assignment.items():
        if domain_id not in id_to_genotype:
            return False, f"Invalid domain_id {domain_id}"
        genotypes[ind_id] = id_to_genotype[domain_id]
    
    # Check Mendelian constraints
    for ind_id in problem.individual_ids:
        individual = problem.individuals[ind_id]
        child_geno = genotypes[ind_id]
        
        father_id = individual.father_id
        mother_id = individual.mother_id
        
        father_in_data = father_id != 0 and father_id in problem.individuals
        mother_in_data = mother_id != 0 and mother_id in problem.individuals
        
        if father_in_data and mother_in_data:
            father_geno = genotypes[father_id]
            mother_geno = genotypes[mother_id]
            if not check_mendelian_ternary(child_geno, father_geno, mother_geno):
                return False, f"Mendelian violation (ternary): child {ind_id}"
        
        elif father_in_data:
            father_geno = genotypes[father_id]
            if not check_mendelian_binary(child_geno, father_geno):
                return False, f"Mendelian violation (binary): child {ind_id}"
        
        elif mother_in_data:
            mother_geno = genotypes[mother_id]
            if not check_mendelian_binary(child_geno, mother_geno):
                return False, f"Mendelian violation (binary): child {ind_id}"
    
    return True, ""


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <input_file.pre> <output_file>")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    try:
        valid, msg = verify(input_file, output_file)
        print(f"Verification: {'VALID' if valid else 'INVALID'}")
        print(f"Message: {msg}")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)