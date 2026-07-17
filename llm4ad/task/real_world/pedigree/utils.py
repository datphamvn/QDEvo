"""
Utility functions for pedigree genotype domain mapping.
"""

from typing import Dict, FrozenSet, Tuple


def get_n_alleles_from_sources(max_0_idx_domain_id_from_assign: int, 
                                max_allele_val_from_obs_alleles: int) -> int:
    """
    Determines the number of unique alleles (n_alleles).
    It considers the maximum allele value explicitly observed (e.g., if allele '4' is seen, n_alleles >= 4)
    and the number of alleles needed to support the highest 0-indexed domain ID from assignments.
    """
    n_needed_for_assign_ids = 1  # Default minimum
    if max_0_idx_domain_id_from_assign >= 0:
        num_domain_items = max_0_idx_domain_id_from_assign + 1
        n = 0
        current_max_items_for_n = 0
        while current_max_items_for_n < num_domain_items:
            n += 1
            current_max_items_for_n = n * (n + 1) // 2
        n_needed_for_assign_ids = n
    
    n_needed_for_obs_alleles = 1  # Default minimum
    if max_allele_val_from_obs_alleles > 0:
        n_needed_for_obs_alleles = max_allele_val_from_obs_alleles
    
    return max(n_needed_for_assign_ids, n_needed_for_obs_alleles, 1)


def get_allele_maps_0_indexed(n_alleles_total: int) -> Tuple[Dict[int, FrozenSet[int]], Dict[FrozenSet[int], int]]:
    """
    Builds two maps for 0-indexed domain IDs:
    1. id_to_genotype: 0-idx ID -> frozenset({allele1, allele2})
    2. genotype_to_id: frozenset({allele1, allele2}) -> 0-idx ID
    
    The mapping follows: 0 -> (1,1), 1 -> (1,2), 2 -> (1,3), ..., k -> (2,2), ...
    """
    id_to_genotype_map: Dict[int, FrozenSet[int]] = {}
    genotype_to_id_map: Dict[FrozenSet[int], int] = {}
    current_0_idx_id = 0
    
    for allele1 in range(1, n_alleles_total + 1):
        for allele2 in range(allele1, n_alleles_total + 1):
            genotype_alleles = frozenset({allele1, allele2})
            id_to_genotype_map[current_0_idx_id] = genotype_alleles
            genotype_to_id_map[genotype_alleles] = current_0_idx_id
            current_0_idx_id += 1
    
    return id_to_genotype_map, genotype_to_id_map


def check_mendelian_ternary(child_genotype: FrozenSet[int], 
                            father_genotype: FrozenSet[int], 
                            mother_genotype: FrozenSet[int]) -> bool:
    """
    Check if child genotype is Mendelian-consistent with both parents.
    
    Returns True if child could inherit one allele from father and one from mother.
    """
    child_alleles = list(child_genotype)
    c_allele1 = child_alleles[0]
    c_allele2 = child_alleles[0] if len(child_alleles) == 1 else child_alleles[1]
    
    # Check if (c_allele1 from father AND c_allele2 from mother) OR
    #          (c_allele1 from mother AND c_allele2 from father)
    if (c_allele1 in father_genotype and c_allele2 in mother_genotype) or \
       (c_allele1 in mother_genotype and c_allele2 in father_genotype):
        return True
    return False


def check_mendelian_binary(child_genotype: FrozenSet[int], 
                           parent_genotype: FrozenSet[int]) -> bool:
    """
    Check if child shares at least one allele with known parent.
    
    Returns True if child and parent share at least one allele.
    """
    return not child_genotype.isdisjoint(parent_genotype)