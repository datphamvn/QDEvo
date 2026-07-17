"""
Data loader for Pedigree problem instances.
Loads instances from local data folder (downloaded from HuggingFace).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, FrozenSet, Set


@dataclass
class Individual:
    """Represents an individual in the pedigree."""
    ind_id: int
    father_id: int  # 0 means unknown/founder
    mother_id: int  # 0 means unknown/founder
    sex: int
    observed_allele1: int  # 0 means unknown
    observed_allele2: int  # 0 means unknown
    
    @property
    def is_founder(self) -> bool:
        """Returns True if individual has no known parents."""
        return self.father_id == 0 and self.mother_id == 0
    
    @property
    def is_genotyped(self) -> bool:
        """Returns True if both alleles are observed."""
        return self.observed_allele1 != 0 and self.observed_allele2 != 0
    
    @property
    def observed_genotype(self) -> Optional[FrozenSet[int]]:
        """Returns observed genotype as frozenset, or None if not fully genotyped."""
        if self.is_genotyped:
            return frozenset({self.observed_allele1, self.observed_allele2})
        return None


@dataclass
class PedigreeProblem:
    """Represents a pedigree problem instance."""
    name: str
    individuals: Dict[int, Individual] = field(default_factory=dict)
    individual_ids: List[int] = field(default_factory=list)  # Order from file
    all_alleles: Set[int] = field(default_factory=set)
    n_alleles: int = 0
    
    def get_topological_order(self) -> List[int]:
        """
        Get individuals in topological order (founders first, then children).
        Returns list of individual IDs.
        """
        # Build dependency graph
        in_degree = {ind_id: 0 for ind_id in self.individual_ids}
        children = {ind_id: [] for ind_id in self.individual_ids}
        
        for ind_id in self.individual_ids:
            ind = self.individuals[ind_id]
            if ind.father_id != 0 and ind.father_id in self.individuals:
                in_degree[ind_id] += 1
                children[ind.father_id].append(ind_id)
            if ind.mother_id != 0 and ind.mother_id in self.individuals:
                in_degree[ind_id] += 1
                children[ind.mother_id].append(ind_id)
        
        # Kahn's algorithm for topological sort
        queue = sorted([ind_id for ind_id, deg in in_degree.items() if deg == 0])
        result = []
        
        while queue:
            ind_id = queue.pop(0)
            result.append(ind_id)
            for child_id in sorted(children[ind_id]):
                in_degree[child_id] -= 1
                if in_degree[child_id] == 0:
                    # Insert in sorted position for determinism
                    inserted = False
                    for i, q_id in enumerate(queue):
                        if child_id < q_id:
                            queue.insert(i, child_id)
                            inserted = True
                            break
                    if not inserted:
                        queue.append(child_id)
        
        return result


def load_pedigree(filename: str) -> PedigreeProblem:
    """
    Load a pedigree problem from a .pre file.
    
    Format: <locus> <ID> <fatherID> <motherID> <sex> <allele1> <allele2>
    """
    problem = PedigreeProblem(name=Path(filename).stem)
    all_alleles: Set[int] = set()
    
    with open(filename, 'r') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) < 7:
                raise ValueError(f"Line {line_num}: Expected at least 7 fields, got {len(parts)}")
            
            # Parse fields
            locus = int(parts[0])
            ind_id = int(parts[1])
            father_id = int(parts[2])
            mother_id = int(parts[3])
            sex = int(parts[4])
            allele1 = int(parts[5])
            allele2 = int(parts[6])
            
            if ind_id in problem.individuals:
                raise ValueError(f"Line {line_num}: Duplicate individual ID {ind_id}")
            
            # Normalize alleles (smaller first)
            if allele1 > allele2:
                allele1, allele2 = allele2, allele1
            
            individual = Individual(
                ind_id=ind_id,
                father_id=father_id,
                mother_id=mother_id,
                sex=sex,
                observed_allele1=allele1,
                observed_allele2=allele2
            )
            
            problem.individuals[ind_id] = individual
            problem.individual_ids.append(ind_id)
            
            # Collect observed alleles
            if allele1 != 0:
                all_alleles.add(allele1)
            if allele2 != 0:
                all_alleles.add(allele2)
    
    problem.all_alleles = all_alleles
    problem.n_alleles = max(all_alleles) if all_alleles else 1
    
    return problem


class GetData:
    """Load pedigree instances from local data directory."""
    
    def __init__(self, data_path: str = 'data/pedigree', split: str = 'demo'):
        """
        Initialize the data loader.
        
        Args:
            data_path: Path to the pedigree data folder
            split: Which split to load ('demo' for training, 'eval' for testing)
        """
        self.data_path = Path(data_path)
        self.split = split
    
    def load_instances(self) -> Dict[str, PedigreeProblem]:
        """
        Load all instances from the specified split.
        
        Returns:
            Dictionary mapping instance name to PedigreeProblem object
        """
        instances = {}
        split_path = self.data_path / self.split
        
        if not split_path.exists():
            raise FileNotFoundError(f"Data path not found: {split_path}")
        
        for pre_file in sorted(split_path.glob('*.pre')):
            instance_name = pre_file.stem
            problem = load_pedigree(str(pre_file))
            instances[instance_name] = problem
        
        return instances
    
    def get_instance_names(self) -> List[str]:
        """Get list of all instance names in the split."""
        split_path = self.data_path / self.split
        if not split_path.exists():
            return []
        return [f.stem for f in sorted(split_path.glob('*.pre'))]


if __name__ == '__main__':
    # Test the data loader
    loader = GetData('data/pedigree', split='demo')
    try:
        instances = loader.load_instances()
        print(f"Loaded {len(instances)} instances:")
        for name, problem in instances.items():
            print(f"  {name}: {len(problem.individuals)} individuals, {problem.n_alleles} alleles")
            print(f"    Topological order: {problem.get_topological_order()}")
    except FileNotFoundError as e:
        print(f"Data not found: {e}")
        print("Please download the data from HuggingFace first.")