from __future__ import annotations

import copy
import random
from typing import List, Optional, Tuple, Any
import numpy as np

from .QDFunction import QDFunction
from ...tools.embedding.EmbeddingsApi import EmbeddingsApi
from sklearn.metrics.pairwise import cosine_similarity
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.operators.survival.rank_and_crowding.metrics import calc_crowding_distance
from pymoo.util.dominator import get_relation
from pymoo.util.dominator import Dominator
from pymoo.indicators.hv import HV
import ast
import re
import black
from radon.complexity import cc_visit
from radon.metrics import h_visit

class QDEvoPopulation:
    """Population management for QDEvo algorithm."""
    
    def __init__(self, embedder: EmbeddingsApi, similarity_threshold: float = 0.95):
        """Initialize QDEvo population.
        
        Args:
            embedder: Embeddings API instance
            similarity_threshold: Cosine similarity threshold used for clustering in survival selection.
        """
        self._individuals: List[QDFunction] = []
        self._generation = 0
        self._embedder = embedder

        # Validate and set similarity threshold for clustering/survival selection
        if not isinstance(similarity_threshold, (float, int)) or not (0.0 <= similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be a number between 0.0 and 1.0")
        self._similarity_threshold = float(similarity_threshold)
        
    def __len__(self) -> int:
        """Get current population size."""
        return len(self._individuals)
    
    def __getitem__(self, index: int) -> QDFunction:
        """Get individual by index."""
        return self._individuals[index]
    
    def __iter__(self):
        """Iterate over population."""
        return iter(self._individuals)
    
    @property
    def generation(self) -> int:
        """Get current generation number."""
        return self._generation
    
    @property
    def similarity_threshold(self) -> float:
        """Get the current cosine similarity threshold used for clustering in survival selection."""
        return self._similarity_threshold

    @similarity_threshold.setter
    def similarity_threshold(self, value: float) -> None:
        """Set the cosine similarity threshold; must be between 0 and 1."""
        if not isinstance(value, (float, int)) or not (0.0 <= value <= 1.0):
            raise ValueError("similarity_threshold must be a number between 0.0 and 1.0")
        self._similarity_threshold = float(value)

    def _remove_comments_and_docstrings(self, source: str) -> str:
        """
        Remove all comments and docstrings from Python source code safely.
        """
        try:
            parsed = ast.parse(source)
        except SyntaxError:
            return source  # fallback if parsing fails

        for node in ast.walk(parsed):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
                # Remove docstring if it exists
                if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                    if isinstance(node.body[0].value.value, str):
                        node.body.pop(0)  # remove docstring safely

        # Convert AST back to source
        cleaned = ast.unparse(parsed)

        # Remove comments manually (lines starting with #)
        cleaned_no_comments = "\n".join(
            line for line in cleaned.splitlines() if not line.strip().startswith("#")
        )

        return cleaned_no_comments

    def _standardize_pep8(self, source: str) -> str:
        """
        Standardize source code to PEP8 using black formatting.
        """
        try:
            return black.format_str(source, mode=black.Mode())
        except Exception:
            return source

    def _get_embedding(self, function: QDFunction) -> None:
        """
        Compute embedding for a Function object after cleaning and standardizing code.
        """
        if self._embedder is None or getattr(function, "embedding", None) is not None:
            return

        source_text = str(function)

        # Remove comments and docstrings
        cleaned = self._remove_comments_and_docstrings(source_text)

        # Standardize formatting
        cleaned = self._standardize_pep8(cleaned)

        try:
            emb = self._embedder.embed(cleaned)
            if isinstance(emb, list):
                emb = emb[0]
            function.embedding = emb
        except Exception:
            # silently ignore embedding failures
            pass
        
    def _analyze_function_metrics(self, source: str):
        """
        Analyze a single-function source code and return:
        - AST node count
        - Cyclomatic complexity
        - Halstead Effort
        """
        # --- AST Node Counts ---
        class NodeCounter(ast.NodeVisitor):
            def __init__(self):
                self.count = 0
            def generic_visit(self, node):
                self.count += 1
                super().generic_visit(node)

        tree = ast.parse(source)
        counter = NodeCounter()
        counter.visit(tree)
        ast_node_count = counter.count

        # --- Cyclomatic Complexity ---
        cc_results = cc_visit(source)
        cyclomatic_complexity = cc_results[0].complexity if cc_results else 1

        # --- Halstead Effort ---
        h_results = h_visit(source)
        halstead_effort = h_results[0].effort if h_results else 0

        return {
            "ast_node_count": ast_node_count,
            "cyclomatic_complexity": cyclomatic_complexity,
            "halstead_effort": halstead_effort
        }
    
    def register_function(self, function: QDFunction) -> None:
        """Register a new function to the population.

        Args:
            function: QDFunction to add to population
        """
        if function is None:
            return

        self._get_embedding(function)
        function.bd = self._analyze_function_metrics(str(function))
        # Add to population
        self._individuals.append(function)

    def get_valid_individuals(self) -> list:
        """
        Get individuals with valid scores.
        Keeps Infinity (Inf), but removes None and NaN.
        """
        return [ind for ind in self._individuals if ind.score is not None and all(s != float('-inf') for s in ind.score)]
    
    def get_sorted_individuals(self, reverse: bool = True) -> List[QDFunction]:
        """Get individuals sorted by score.
        
        Args:
            reverse: If True, sort in descending order (best first)
            
        Returns:
            List of sorted individuals
        """
        valid_individuals = self.get_valid_individuals()
        if not valid_individuals:
            return []

        # Use Dominator.get_relation for dominance-based ordering.
        # Dominator assumes minimization, so negate scores (we maximize objectives).
        from functools import cmp_to_key

        def _cmp(a: QDFunction, b: QDFunction) -> int:
            sa = np.asarray(a.score, dtype=float)
            sb = np.asarray(b.score, dtype=float)

            rel = Dominator.get_relation(-sa, -sb, 0.0, 0.0)
            if rel == 1:
                # a dominates b -> a should come before b when reverse=True
                return -1 if reverse else 1
            elif rel == -1:
                # b dominates a -> b should come before a when reverse=True
                return 1 if reverse else -1
            else:
                # nondominated: consider them equal (stable order)
                return 0

        return sorted(valid_individuals, key=cmp_to_key(_cmp))
    
    def select_random(self) -> 'QDFunction':
        """
        Select a parent for random mutation completely at random.

        Returns:
            Selected QDFunction individual
        """
        valid_individuals = self.get_valid_individuals()
        if not valid_individuals:
            return None
        return random.choice(valid_individuals)
    
    def select_for_crossover(self, selection_num: int = 10) -> list:
        """
        Select pairs of parents for crossover using random selection.
        - Each pair: (better parent, worse parent)
        - selection_num: total number of individuals to select (should be even)
        
        Returns:
            List of tuples (parent1, parent2)
        """
        valid_individuals = self.get_valid_individuals()
        if len(valid_individuals) < 2:
            return []

        # Ensure selection_num is even
        if selection_num % 2 != 0:
            selection_num += 1

        # Randomly select individuals (without replacement if possible,
        # otherwise sample with replacement)
        if selection_num <= len(valid_individuals):
            selected = random.sample(valid_individuals, selection_num)
        else:
            # Allow duplicates if selection_num is larger than population
            selected = [random.choice(valid_individuals) for _ in range(selection_num)]

        # Form pairs in steps of 2, ordering by score[0]
        pairs = []
        for i in range(0, len(selected) - 1, 2):
            p1, p2 = selected[i], selected[i + 1]
            
            s1 = np.array(p1.score, dtype=float)
            s2 = np.array(p2.score, dtype=float)

            # Use Dominator.get_relation for dominance check (Dominator expects minimization)
            rel = Dominator.get_relation(-s1, -s2, 0.0, 0.0)
            if rel == 1:
                # p1 dominates p2
                pairs.append((p1, p2))
            else:
                # p2 dominates p1 or p1 and p2 are non dominated
                pairs.append((p2, p1))

        return pairs

    
    def get_diversity_sample(self, sample_size: int = 5) -> List[QDFunction]:
        """Get a diverse sample of individuals for analysis.
        
        Args:
            sample_size: Number of individuals to sample
            
        Returns:
            List of diverse individuals
        """
        valid_individuals = self.get_valid_individuals()
        
        if len(valid_individuals) <= sample_size:
            return valid_individuals
        
        # Use score-based sampling to get diverse representation
        sorted_individuals = self.get_sorted_individuals()
        
        if sample_size == 1:
            return [sorted_individuals[0]]
        
        # Sample across the performance spectrum
        indices = np.linspace(0, len(sorted_individuals) - 1, sample_size, dtype=int)
        return [sorted_individuals[i] for i in indices]
    
    def clear(self) -> None:
        """Clear the population."""
        self._individuals.clear()
        self._generation = 0
        self._best_individual = None
        self._best_score = float('-inf')
    
    def next_generation(self) -> None:
        """Advance to next generation."""
        self._generation += 1
    
    def get_statistics(self) -> dict:
        """Get population statistics including Pareto front count and best/fastest individuals."""

        valid_individuals = self.get_valid_individuals()
        
        if not valid_individuals:
            return {
                'size': len(self._individuals),
                'valid_count': 0,
                'best': None,
                'fastest': None,
                'pareto_count': 0,
                'generation': self._generation
            }

        objs = np.array([-np.asarray(ind.score) for ind in valid_individuals])  # maximize all objectives

        # Non-dominated sorting
        nds = NonDominatedSorting()
        fronts = nds.do(objs, only_non_dominated_front=False)
        rank0 = fronts[0]  # indices of Pareto front (non-dominated individuals)

        # Best and fastest scores
        best_score = max([ind.score[0] for ind in valid_individuals])
        fastest_score = max([ind.score[1] for ind in valid_individuals])

        return {
            'size': len(self._individuals),
            'valid_count': len(valid_individuals),
            'best': best_score,
            'fastest': fastest_score,
            'pareto_count': len(rank0),
            'generation': self._generation
        }
    
    def survival_selection(self, method: str, offspring: list) -> None:
        """
        Dispatcher for survival selection strategies.
        
        Parameters:
        - method: "embedding", "cell", or "nsga2"
        - offspring: List of new candidates to merge and select from
        """
        if method == "embedding":
            survivors = self.embedding_survival(offspring)
        elif method == "cell":
            survivors = self.cell_survival(offspring)
        elif method == "nsga2":
            survivors = self.nsga2_survival(offspring)
        elif method == "hybrid":
            survivors = self.hybrid_survival(offspring)
        elif method == "novelty":
            survivors = self.novelty_survival(offspring)
        else:
            raise ValueError(f"Unknown survival method: {method}")
        
        if survivors:
            self._individuals = survivors

    def novelty_survival(self, offspring: list, k: int = 15, max_size: int = 30) -> list[QDFunction]:
        """
        Survival Selection using NSGA-II with Novelty as an additional objective.
        
        1. Calculates Novelty Score (average distance to k-nearest neighbors).
        2. Merges Novelty Score into the Objectives list (Fitness + Novelty).
        3. Performs Non-Dominated Sorting (Pareto fronts) on this hybrid objective space.
        """
        if offspring:
            self._individuals.extend([ind for ind in offspring if ind is not None])

        valid_individuals = self.get_valid_individuals()
        if not valid_individuals:
            return None
        
        try:
            embs = np.array([ind.embedding for ind in valid_individuals])
            sim_matrix = cosine_similarity(embs)
            dist_matrix = np.maximum(0, 1.0 - sim_matrix)
            effective_k = min(k, len(valid_individuals) - 1)
            
            if effective_k > 0:
                for i, ind in enumerate(valid_individuals):
                    dists = dist_matrix[i]
                    sorted_dists = np.sort(dists)
                    nearest_k_dists = sorted_dists[1 : effective_k + 1]
                    ind.novelty_score = np.mean(nearest_k_dists)
            else:
                for ind in valid_individuals:
                    ind.novelty_score = 1.0

        except Exception as e:
            print(f"Novelty calculation failed: {e}")
            for ind in valid_individuals:
                ind.novelty_score = 0.0
        
        F = []
        for ind in valid_individuals:
            objs = list(ind.score) + [ind.novelty_score]
            neg_objs = [-float(x) for x in objs]
            F.append(neg_objs)
            
        F = np.array(F)
        fronts = NonDominatedSorting().do(F)
        
        survivors = []
        for front in fronts:
            if len(survivors) + len(front) <= max_size:
                survivors.extend([valid_individuals[i] for i in front])
            else:
                front_objs = F[front]
                crowding_of_front = calc_crowding_distance(front_objs)
                sorted_indices = np.argsort(-crowding_of_front)
                num_needed = max_size - len(survivors)
                best_in_front = [front[i] for i in sorted_indices[:num_needed]]
    
                survivors.extend([valid_individuals[i] for i in best_in_front])
                break

        return survivors

    def hybrid_survival(self, offspring: list) -> list[QDFunction]:
        """
        Merges two survivor lists, removing duplicates based on unique ID.
        """
        embedding_survivors = self.embedding_survival(offspring)
        cell_survivors = self.cell_survival(offspring)
        unique_map = {}
        
        for ind in embedding_survivors:
            unique_map[ind.id] = ind
            
        for ind in cell_survivors:
            unique_map[ind.id] = ind
            
        return list(unique_map.values())

    def embedding_survival(self, offspring: list) -> List[QDFunction]:
        """
        Perform survival selection by clustering on embeddings and keeping non-dominated
        individuals (maximize all objectives) inside each cluster.
        Each individual joins a cluster only if its similarity to all members >= threshold.
        """
        if offspring:
            self._individuals.extend([ind for ind in offspring if ind is not None])

        valid_individuals = self.get_valid_individuals()
        if not valid_individuals:
            return None

        clusters = []
        similarity_threshold = self._similarity_threshold
        for ind in valid_individuals:
            emb_a = getattr(ind, "embedding", None)
            if emb_a is None:
                continue

            placed = False
            for cluster in clusters:
                all_similar = True
                for member in cluster:
                    emb_b = getattr(member, "embedding", None)
                    if emb_b is None:
                        all_similar = False
                        break
                    try:
                        sim = float(cosine_similarity([emb_a], [emb_b])[0][0])
                    except Exception:
                        sim = 0.0
                    if sim < similarity_threshold:
                        all_similar = False
                        break
                if all_similar:
                    cluster.append(ind)
                    placed = True
                    break

            if not placed:
                clusters.append([ind])

        survivors = []
        for cluster in clusters:
            if len(cluster) == 1:
                survivors.append(cluster[0])
                continue

            non_dominated = []
            for a in cluster:
                dominated = False
                for b in cluster:
                    if a is b:
                        continue
                    rel = Dominator.get_relation(-np.asarray(a.score), -np.asarray(b.score), 0.0, 0.0)
                    if rel == -1:  # b dominates a
                        dominated = True
                        break
                if not dominated:
                    non_dominated.append(a)

            survivors.extend(non_dominated)

        return survivors

    def cell_survival(self, offspring: list) -> List[QDFunction]:
        """
        Survival selection: Discretize BD space into a grid and keep 
        only non-dominated individuals per cell.
        """
        bd_bin_sizes = {
            "ast_node_count": 5, 
            "cyclomatic_complexity": 1, 
            "halstead_effort": 10
        }

        if offspring:
            self._individuals.extend([ind for ind in offspring if ind is not None])

        valid_individuals = self.get_valid_individuals()
        if not valid_individuals:
            return None

        def bd_to_cell(bd):
            cell = []
            for key, bin_size in bd_bin_sizes.items():
                val = bd.get(key, 0)
                cell.append(int(val // bin_size))
            return tuple(cell)

        cell_map = {}
        for ind in valid_individuals:
            cell_key = bd_to_cell(ind.bd)
            if cell_key not in cell_map:
                cell_map[cell_key] = []
            cell_map[cell_key].append(ind)

        survivors = []
        for cell_inds in cell_map.values():
            if len(cell_inds) == 1:
                survivors.append(cell_inds[0])
                continue

            non_dominated = []
            for a in cell_inds:
                dominated = False
                for b in cell_inds:
                    if a is b: continue
                    rel = Dominator.get_relation(-np.asarray(a.score), -np.asarray(b.score), 0.0, 0.0)
                    if rel == -1:
                        dominated = True
                        break
                if not dominated:
                    non_dominated.append(a)
            survivors.extend(non_dominated)

        return survivors

    def nsga2_survival(self, offspring: list, max_size = 30) -> List[QDFunction]:
        """
        NSGA-II survivor selection.
        Assumes:
          - ind.score is iterable of objective values (MAXIMIZATION)
          - population size is bounded by max_size
        """
        if offspring:
            self._individuals.extend([ind for ind in offspring if ind is not None])

        valid_individuals = self.get_valid_individuals()
        if len(valid_individuals) <= max_size:
            self._individuals = valid_individuals
            return None
        
        F = np.array(
            [-np.asarray(ind.score, dtype=np.float64) for ind in valid_individuals]
        )

        fronts = NonDominatedSorting().do(F)

        survivors = []

        for front in fronts:
            if len(survivors) + len(front) <= max_size:
                survivors.extend([valid_individuals[i] for i in front])
            else:
                cd = calc_crowding_distance(F[front])
                order = np.argsort(-cd)

                for idx in order:
                    if len(survivors) < max_size:
                        survivors.append(valid_individuals[front[idx]])
                    else:
                        break
                break

        return survivors