from __future__ import annotations

import concurrent.futures
import copy
import random
import re
import time
import traceback
import threading
from threading import Thread
from typing import Optional, Literal, List, Dict, Tuple
import numpy as np

from .population import QDEvoPopulation
from .profiler import QDEvoProfiler
from .prompt import QDEvoPrompt
from .sampler import QDEvoSampler
from .resume import QDEvoResume
from ...base import (
    Evaluation, LLM, Program, TextFunctionProgramConverter, SecureEvaluator
)
from ...tools.profiler import ProfilerBase
from ...tools.embedding.EmbeddingsApi import EmbeddingsApi
from .QDFunction import QDFunction

class QDEvo:
    """Quality Diversity Evolution (QDEvo) algorithm for automated heuristic design.
    
    to evolve high-performing heuristic algorithms. It uses three main operators:
    - Crossover: 2-parent crossover operation for combining successful algorithms
    - Mutation: 1-parent mutation operation for exploring algorithm variations
    
    These operators can be enabled/disabled via configuration parameters.
    """
    
    def __init__(self,
                llm: LLM,
                embedder: EmbeddingsApi,
                evaluation: Evaluation,
                profiler: ProfilerBase,
                max_generations: Optional[int] = 10,
                max_sample_nums: Optional[int] = 100,
                init_pop_size: int = 10,  # Target number of valid individuals for initialization
                selection_num: int = 2,
                objs_num: int = 2,
                error_acp_rate: float = 0.1,
                # Harmony search parameters
                hm_size: int = 5,
                hmcr: float = 0.9,
                par: float = 0.3,
                bandwidth: float = 0.1,
                max_iter_hs: int = 5,
                # Evolution parameters
                use_crossover: bool = True,
                use_mutation: bool = True,
                use_harmony_search: bool = False,
                # Mutation type controls
                use_mutation_random: bool = True,
                use_mutation_reflection: bool = True,
                use_mutation_runtime: bool = True,
                # Population similarity threshold for survival selection
                similarity_threshold: float = 0.95,
                # Execution parameters
                num_samplers: int = 1,
                num_evaluators: int = 1,
                temperature: float = 0.7,
                timeout: int = 60,
                # Reflection parameters
                flash_reflection: bool = True,
                comprehensive_reflection: bool = True,
                use_repair: bool = True,
                survival_method: str = 'hybrid',
                *,
                resume_mode: bool = False,
                resume_log_dir: Optional[str] = None,
                debug_mode: bool = False,
                multi_thread_or_process_eval: Literal['thread', 'process'] = 'thread',
                **kwargs):
        """Initialize QDEvo algorithm.
        
        Args:
            llm: LLM instance for code generation
            evaluation: Evaluation instance for fitness calculation
            profiler: Profiler for logging (optional)
            max_generations: Maximum number of generations
            max_sample_nums: Maximum number of function evaluations
            init_pop_size: Target number of valid individuals for initialization (default: 10)
                        Initialization stops when this many valid individuals are generated.
                        Similar to MEoH's pop_size // 4 stopping condition.
                        NOTE: This is adaptive - if some individuals fail evaluation,
                        sampling continues until init_pop_size valid individuals exist.
            selection_num: Number of individuals for selection
            hm_size: Harmony memory size
            hmcr: Harmony memory consideration rate
            par: Pitch adjustment rate
            bandwidth: Bandwidth for pitch adjustment
            max_iter_hs: Maximum harmony search iterations
            use_crossover: Whether to use crossover operator
            use_mutation: Whether to use mutation operator
            num_samplers: Number of parallel samplers
            num_evaluators: Number of parallel evaluators
            temperature: LLM temperature
            timeout: Evaluation timeout
            flash_reflection: Whether to use flash reflection
            comprehensive_reflection: Whether to use comprehensive reflection
            resume_mode: Whether to resume from previous experiment
            resume_log_dir: Directory to resume from
            debug_mode: Whether to enable debug mode
            multi_thread_or_process_eval: Evaluation execution mode
            **kwargs: Additional arguments for SecureEvaluator
        """
        # Store configuration
        self._template_program_str = evaluation.template_program
        self._task_description_str = evaluation.task_description
        self._max_generations = max_generations
        self._max_sample_nums = max_sample_nums
        self._init_pop_size = init_pop_size  # Target valid individuals for initialization
        self._selection_num = selection_num
        self._objs_num = objs_num
        self._error_acp_rate = error_acp_rate
        # Harmony search parameters
        self._hm_size = hm_size
        self._hmcr = hmcr
        self._par = par
        self._bandwidth = bandwidth
        self._max_iter_hs = max_iter_hs
        
        # Evolution parameters
        self._use_crossover = use_crossover
        self._use_mutation = use_mutation

        # Mutation type switches
        self._use_mutation_random = use_mutation_random
        self._use_mutation_reflection = use_mutation_reflection
        self._use_mutation_runtime = use_mutation_runtime
        
        # Execution parameters
        self._num_samplers = num_samplers
        self._num_evaluators = num_evaluators
        self._temperature = temperature
        self._timeout = timeout
        self._debug_mode = debug_mode
        self._multi_thread_or_process_eval = multi_thread_or_process_eval
        # Repair control
        self._use_repair = use_repair
        
        # Reflection parameters
        self._flash_reflection_enabled = flash_reflection
        self._comprehensive_reflection_enabled = comprehensive_reflection
        
        # Resume parameters
        self._resume_mode = resume_mode
        self._resume_log_dir = resume_log_dir
        
        # Function to be evolved
        self._function_to_evolve: QDFunction = TextFunctionProgramConverter.text_to_function(self._template_program_str)
        self._function_to_evolve_name: str = self._function_to_evolve.name
        self._template_program: Program = TextFunctionProgramConverter.text_to_program(self._template_program_str)

        self._survival_method = survival_method
        
        # Validate similarity_threshold
        if not isinstance(similarity_threshold, (float, int)) or not (0.0 <= similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be a number between 0.0 and 1.0")
        self._similarity_threshold = float(similarity_threshold)
        
        # Initialize components
        self._population = QDEvoPopulation(embedder, similarity_threshold=self._similarity_threshold)
        llm.debug_mode = debug_mode
        self._sampler = QDEvoSampler(llm, self._template_program_str)
        self._evaluator = SecureEvaluator(evaluation, debug_mode=debug_mode, timeout=timeout, **kwargs)
        self._profiler = profiler
        self._prompt_generator = QDEvoPrompt()
        
        # Statistics
        self._tot_sample_nums = 0
        self._generation = 1
        
        # Reflection state
        self._good_experiences: List[str] = []
        self._bad_experiences: List[str] = []
        self._comprehensive_memory = ""
        self._flash_memory = {"analyze": "", "exp": ""}
        
        # Error tracking
        self._error_functions: List[QDFunction] = []
        
        # Multi-thread executor for evaluation
        assert multi_thread_or_process_eval in ['thread', 'process']
        if multi_thread_or_process_eval == 'thread':
            self._evaluation_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=num_evaluators
            )
        else:
            self._evaluation_executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=num_evaluators
            )

        # Thread pool for concurrent LLM sampling + embedding. When num_samplers == 1
        # this behaves exactly like the previous sequential implementation.
        self._num_samplers = max(1, int(num_samplers))
        self._sampler_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._num_samplers
        )
        # Guards all shared mutable state touched by _sample_evaluate_register
        # (population, counters, profiler, error list) so it is safe to run many
        # samplers concurrently.
        self._state_lock = threading.Lock()
        
        # Resume functionality
        if self._resume_mode and self._resume_log_dir:
            self._resume_handler = QDEvoResume(self._resume_log_dir)
            if self._resume_handler.can_resume():
                self._restore_from_checkpoint()
        
        # Pass parameters to profiler
        if profiler is not None:
            self._profiler.record_parameters(llm, evaluation, self)

    def _restore_from_checkpoint(self):
        """Restore experiment state from checkpoint."""
        if not hasattr(self, '_resume_handler'):
            return
            
        print("Restoring QDEvo experiment from checkpoint...")
        
        # Restore population
        restored_samples = self._resume_handler.restore_population(
            self._population, self._template_program_str
        )
        self._tot_sample_nums = restored_samples
        
        # Restore reflections
        good_exp, bad_exp, comp_memory = self._resume_handler.restore_reflections()
        self._good_experiences = good_exp
        self._bad_experiences = bad_exp
        if comp_memory:
            self._comprehensive_memory = comp_memory
        
        # Restore statistics
        stats = self._resume_handler.restore_experiment_statistics()
        self._generation = stats['generations'] if stats['generations'] > 0 else 1
        
        print(f"Restored {restored_samples} samples, {self._generation} generations")
        print(f"Population size: {len(self._population)}")

    def _sample_evaluate_register(self, prompt: str, operation_type: str = "unknown") -> QDFunction:
        """Sample, evaluate and register a function.
        
        Args:
            prompt: Prompt for LLM
            operation_type: Type of operation for logging
            
        Returns:
            Generated function or None if failed
        """
        # Debug prompts if in debug mode
        if self._debug_mode:
            print(f"\n=== QDEvo {operation_type.upper()} PROMPTS ===")
            print(f"User: {prompt}")
            print("=== END PROMPTS ===\n")
        
        # Step 1: Sampling
        sample_start = time.time()
        raw_response = None
        try:
            # Try new method that returns raw response for debugging
            if hasattr(self._sampler, 'get_thought_and_function_with_response'):
                thought, func, raw_response = self._sampler.get_thought_and_function_with_response(prompt)
            else:
                # Fallback to original method
                thought, func = self._sampler.get_thought_and_function(prompt)
            sample_time = time.time() - sample_start
        except Exception as e:
            print(f"❌ {operation_type}: Sampling failed - {e}")
            if self._debug_mode:
                traceback.print_exc()
            return None
        
        if self._debug_mode:
            print("\n\n\n")
            print("Sampled function: ", func)
            print("\n\n\n")
            print("Sampled thought: ", thought)
        
        # Step 2: Validation
        if func is None or thought is None or thought == "{}":
            # print(f"❌ {operation_type}: No function extracted")
            # if raw_response is not None:
            #     print(f"   Raw LLM response ({len(raw_response)} chars):")
            #     print(f"   {'-'*50}")
            #     print(f"   {raw_response}")
            #     print(f"   {'-'*50}")
            return None
        
        if func is not None and not isinstance(func, QDFunction):
            qd_func = QDFunction(
                name=func.name,
                args=func.args,
                body=func.body,
                return_type=func.return_type,
                docstring=func.docstring,
                score=func.score,
                evaluate_time=func.evaluate_time,
                sample_time=func.sample_time,
            )
            qd_func.algorithm = func.algorithm
            if hasattr(func, 'entire_code'):
                qd_func.entire_code = func.entire_code
            func = qd_func
        
        # Step 3: Program conversion and evaluation
        try:
            program = TextFunctionProgramConverter.function_to_program(func, self._template_program)
            if program is None:
                print(f"❌ {operation_type}: Function to program conversion failed")
                return None
            
            eval_future = self._evaluation_executor.submit(
                self._evaluator.evaluate_program_with_error_and_time,
                program
            )
            score, error_info, eval_time = eval_future.result()
            
            # Handle evaluation errors - save to function, only log in debug mode
            if error_info is not None:
                func.error = error_info
                if self._debug_mode:
                    print(f"⚠️ Evaluation exception")
                    print(f"    Error type: {error_info.get('error_type', 'Unknown')}")
                    print(f"    Message: {error_info.get('error_msg', 'No message')}")
                    print(f"    Traceback:\n{error_info.get('traceback', '')}")
                    with self._state_lock:
                        self._error_functions.append(func)
            else:
                func.error = None
        except Exception as e:
            print(f"❌ {operation_type}: Evaluation failed - {e}")
            if self._debug_mode:
                traceback.print_exc()
            return None
        
        # Step 4: Set attributes and register
        if isinstance(score, (tuple, list)):
            score = tuple(-np.inf if x is None else x for x in score)
            print("way 1")
        elif isinstance(score, np.ndarray):
            score = np.where(np.array(score) == None, -np.inf, score)
            print("way 2")
        elif score is None:
            score = [-np.inf]*self._objs_num
            print("way 3")
        
        if self._debug_mode:
            print(f"\n\n\n")
            print(f"Evaluated function score: {score}")
            print("First score: ", score[0])
            print("Second score: ", score[1])
            print(f"\n\n\n")
            
        func.score = score
        func.evaluate_time = eval_time
        func.algorithm = thought if thought else ""
        func.sample_time = sample_time

        # Compute the code embedding here (outside the shared-state lock) so that,
        # when num_samplers > 1, multiple samplers embed concurrently. The population's
        # register_function() reuses an already-computed embedding.
        try:
            self._population._get_embedding(func)
        except Exception:
            pass

        # Decide admission to the archive before taking the lock (pure function of score).
        if isinstance(func.score, np.ndarray):
            is_all_neg_inf = np.all(func.score == -np.inf)
        else:
            is_all_neg_inf = func.score == [-np.inf] * self._objs_num

        # Serialize every shared-state mutation (profiler, counters, archive) so the
        # sampler thread pool is safe to run concurrently.
        with self._state_lock:
            try:
                if self._profiler is not None:
                    self._profiler.register_function(func)
                    if hasattr(self._profiler, 'register_population'):
                        self._profiler.register_population(self._population)

                self._tot_sample_nums += 1
            except Exception as e:
                print(f"⚠️  {operation_type}: Registration failed - {e}")
                if self._debug_mode:
                    traceback.print_exc()
                return None

            if (not is_all_neg_inf) or (random.random() < self._error_acp_rate):
                self._population.register_function(func)

        # Step 8: Final summary
        thought_preview = thought[:50] + ('...' if len(thought) > 50 else '') if thought else 'None'
        print(f"✅ {operation_type}: Complete! Score={score}, Thought='{thought_preview}'")
        return func
    
    def _remaining_budget(self) -> int:
        """Number of samples still allowed under max_sample_nums."""
        if self._max_sample_nums is None:
            return 10 ** 9
        return max(0, self._max_sample_nums - self._tot_sample_nums)

    def _run_prompts_parallel(self, tasks: List[Tuple[str, str]]) -> List[Optional[QDFunction]]:
        """Sample, evaluate and register a batch of prompts concurrently.

        With ``num_samplers == 1`` (default) this is exactly the previous sequential
        behavior. With ``num_samplers > 1`` the LLM calls, evaluations and embedding
        requests for the batch run on a thread pool, while all shared-state mutations
        remain serialized by ``self._state_lock``.

        Args:
            tasks: list of ``(prompt, operation_type)`` tuples.

        Returns:
            list of ``QDFunction`` (or ``None`` on failure) in the same order as ``tasks``.
        """
        if not tasks:
            return []

        # Respect the sampling budget: never dispatch more than what remains.
        budget = self._remaining_budget()
        if budget <= 0:
            return []
        if len(tasks) > budget:
            tasks = tasks[:budget]

        if self._num_samplers <= 1 or len(tasks) == 1:
            return [self._sample_evaluate_register(prompt, op) for prompt, op in tasks]

        futures = [
            self._sampler_executor.submit(self._sample_evaluate_register, prompt, op)
            for prompt, op in tasks
        ]
        results: List[Optional[QDFunction]] = []
        for future in futures:  # keep submission order for stable parent/child logging
            try:
                results.append(future.result())
            except Exception:
                if self._debug_mode:
                    traceback.print_exc()
                results.append(None)
        return results

    def _init_population(self):
        """Initialize population with diverse algorithms.
        
        Initialization continues until init_pop_size valid individuals are generated.
        This is adaptive: if some individuals fail evaluation, sampling continues.
        Similar to MEoH's stopping condition (pop_size // 4 valid individuals).
        
        NOTE: Unlike MEoH which maintains a fixed population size during evolution,
        QDEvo uses an unbounded archive where population size is naturally limited
        by similarity-based clustering and Pareto optimality.
        """
        print("Initializing QDEvo population...")
        print(f"Target: {self._init_pop_size} valid individuals")
        
        iteration = 0
        while True:
            # Check stopping conditions
            if self._tot_sample_nums >= self._max_sample_nums:
                print(f"Reached max_sample_nums ({self._max_sample_nums})")
                break
            
            # Check if we have enough valid individuals
            valid_count = len(self._population.get_valid_individuals())
            if valid_count >= self._init_pop_size:
                print(f"Reached target valid individuals: {valid_count}/{self._init_pop_size}")
                break

            # Sample a wave of individuals in parallel. The wave is bounded by how many
            # valid individuals we still need and by the number of samplers, so behavior
            # matches the sequential loop when num_samplers == 1.
            need = self._init_pop_size - valid_count
            wave = max(1, min(self._num_samplers, need))
            tasks = []
            for _ in range(wave):
                iteration += 1
                prompt = self._prompt_generator.get_initial_prompt(
                    self._task_description_str,
                    self._function_to_evolve,
                )
                tasks.append((prompt, f"initialization_{iteration}"))
            self._run_prompts_parallel(tasks)
        
        final_valid = len(self._population.get_valid_individuals())
        print(f"Initialized population: {len(self._population)} total, {final_valid} valid individuals")
        
        # Ensure we have enough valid individuals for evolution
        if final_valid < self._selection_num:
            print(f"WARNING: Only {final_valid} valid individuals, less than selection_num ({self._selection_num})")
        
        # Log population statistics
        if self._profiler and hasattr(self._profiler, 'register_population'):
            self._profiler.register_population(self._population)

    def _flash_reflection(self) -> Dict[str, str]:
        """Perform flash reflection on recent algorithms."""
        if not self._flash_reflection_enabled:
            return {"analyze": "", "exp": ""}
        
        # Get diverse sample for analysis
        sample_algorithms = self._population.get_diversity_sample(5)
        
        if len(sample_algorithms) < 2:
            return {"analyze": "", "exp": ""}
        
        try:
            # Generate flash reflection
            # Format algorithms for analysis
            algorithms_text = ""
            for i, alg in enumerate(sample_algorithms):
                suffix = "th" if 11 <= i + 1 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get((i + 1) % 10, "th")
                algorithms_text += f"[Heuristics {i + 1}{suffix}]\n"
                algorithms_text += f"{str(alg)}\n\n"
            
            prompt = self._prompt_generator.get_flash_reflection_prompt(
                self._task_description_str, 
                algorithms_text,
                {"analyze": "str", "exp": "str"}
            )
            
            if self._debug_mode:
                print(f"\n=== QDEvo FLASH REFLECTION SYSTEM PROMPT ===")
                system_prompt = self._sampler._prompt_generator.get_system_reflector_prompt()
                print(system_prompt)
                print(f"=== END FLASH REFLECTION SYSTEM PROMPT ===\n")
                
                print(f"\n=== QDEvo FLASH REFLECTION USER PROMPT ===")
                print(prompt)
                print(f"=== END FLASH REFLECTION USER PROMPT ===\n")
            
            response = self._sampler.get_flash_reflection_response(prompt)
            
            # Parse response
            analysis, experience = self._parse_flash_reflection(response)
            
            result = {"analyze": analysis, "exp": experience}
            self._flash_memory = result
            
            # Log reflection
            if self._profiler and hasattr(self._profiler, 'log_reflection'):
                self._profiler.log_reflection('flash', response, True)
            
            if self._debug_mode:
                print(f"Flash reflection - Analysis: {analysis[:100]}...")
                print(f"Flash reflection - Experience: {experience[:100]}...")
            
            return result
            
        except Exception as e:
            if self._debug_mode:
                print(f"Flash reflection failed: {e}")
            return {"analyze": "", "exp": ""}

    def _comprehensive_reflection(self) -> str:
        """Perform comprehensive reflection for long-term learning."""
        if not self._comprehensive_reflection_enabled:
            return self._comprehensive_memory
        
        try:
            # Generate comprehensive reflection
            good_reflection = '\n\n'.join(self._good_experiences) if self._good_experiences else "None"
            bad_reflection = '\n\n'.join(self._bad_experiences) if self._bad_experiences else "None"
            current_reflection = self._flash_memory.get("exp", "")
            
            prompt = self._prompt_generator.get_comprehensive_reflection_prompt(
                current_reflection,
                good_reflection,
                bad_reflection
            )
            
            if self._debug_mode:
                print(f"\n=== QDEvo COMPREHENSIVE REFLECTION SYSTEM PROMPT ===")
                system_prompt = self._sampler._prompt_generator.get_system_reflector_prompt()
                print(system_prompt)
                print(f"=== END COMPREHENSIVE REFLECTION SYSTEM PROMPT ===\n")
                
                print(f"\n=== QDEvo COMPREHENSIVE REFLECTION USER PROMPT ===")
                print(prompt)
                print(f"=== END COMPREHENSIVE REFLECTION USER PROMPT ===\n")
            
            response = self._sampler.get_comprehensive_reflection_response(prompt)
            
            self._comprehensive_memory = response
            
            # Log reflection
            if self._profiler and hasattr(self._profiler, 'log_reflection'):
                self._profiler.log_reflection('comprehensive', response, True)
            
            if self._debug_mode:
                print(f"Comprehensive reflection: {response[:100]}...")
            
            return response
            
        except Exception as e:
            if self._debug_mode:
                print(f"Comprehensive reflection failed: {e}")
            return self._comprehensive_memory

    def _crossover(self) -> List[QDFunction]:
        """Perform crossover operations."""
        if not self._use_crossover:
            return []
        
        parent_pairs = self._population.select_for_crossover(self._selection_num)
        if not parent_pairs:
            return []

        # Build every crossover prompt first, then sample the whole batch concurrently
        # (bounded by num_samplers inside _run_prompts_parallel).
        tasks: List[Tuple[str, str]] = []
        pair_meta: List[Tuple[QDFunction, QDFunction]] = []
        for parent1, parent2 in parent_pairs:
            try:
                prompt = self._prompt_generator.get_crossover_prompt(
                    self._task_description_str, 
                    self._function_to_evolve, 
                    parent1,
                    parent2,
                    self._flash_memory.get("analyze", ""),
                    self._comprehensive_memory
                )
            except Exception as e:
                if self._debug_mode:
                    print(f"Crossover prompt build failed: {e}")
                continue
            tasks.append((prompt, "crossover"))
            pair_meta.append((parent1, parent2))

        children = self._run_prompts_parallel(tasks)

        offspring = [child for child in children if child is not None]

        # Log crossover (order preserved, so parents map to their child)
        if self._profiler and hasattr(self._profiler, 'log_crossover'):
            for (parent1, parent2), child in zip(pair_meta, children):
                self._profiler.log_crossover(
                    parent1.score,
                    parent2.score,
                    child.score if child else None
                )

        return offspring

    def _mutation(self) -> List[QDFunction]:
        """Perform one mutation of each type: reflection-guided, runtime-focused, and random."""
        if not self._use_mutation:
            return []

        offspring = []

        # Build list of enabled mutation types
        mutation_types = []
        if self._use_mutation_random:
            mutation_types.append("random")
        if self._use_mutation_reflection:
            mutation_types.append("reflection")
        if self._use_mutation_runtime:
            mutation_types.append("runtime")

        # No mutation types enabled
        if not mutation_types:
            if self._debug_mode:
                print("Mutation operator enabled but no mutation types selected (random/reflection/runtime).")
            return offspring

        if self._debug_mode:
            print(f"Enabled mutation types: {mutation_types}")

        # Build one prompt per enabled mutation type, then sample them concurrently
        # (bounded by num_samplers inside _run_prompts_parallel).
        tasks: List[Tuple[str, str]] = []
        meta: List[Tuple[str, QDFunction]] = []
        for mutation_type in mutation_types:
            mutation_type = mutation_type.strip().lower()  # ensure no hidden spaces
            try:
                if mutation_type == "random":
                    parent = self._population.select_random()
                    prompt = self._prompt_generator.get_random_mutation_prompt(
                        self._task_description_str, 
                        self._function_to_evolve,
                        code=parent,
                    )

                elif mutation_type == "reflection":
                    parent = self._population.select_random()
                    reflection = self._comprehensive_memory
                    prompt = self._prompt_generator.get_reflection_mutation_prompt(
                        self._task_description_str, 
                        self._function_to_evolve, 
                        reflection=reflection,
                        code=parent,
                    )

                elif mutation_type == "runtime":
                    parent = self._population.select_random()
                    prompt = self._prompt_generator.get_runtime_mutation_prompt(
                        self._task_description_str, 
                        self._function_to_evolve,
                        code=parent,
                    )

                else:
                    if self._debug_mode:
                        print(f"Unknown mutation type: {mutation_type}")
                    continue

            except Exception as e:
                if self._debug_mode:
                    print(f"{mutation_type.capitalize()} mutation prompt build failed: {e}")
                continue

            tasks.append((prompt, mutation_type))
            meta.append((mutation_type, parent))

        children = self._run_prompts_parallel(tasks)

        offspring = [child for child in children if child is not None]

        # Log mutation (order preserved, so parent maps to its child)
        if self._profiler and hasattr(self._profiler, 'log_mutation'):
            for (mutation_type, parent), child in zip(meta, children):
                self._profiler.log_mutation(
                    mutation_type=mutation_type,
                    parent_score=parent.score if parent and parent.score else None,
                    child_score=child.score if child else None
                )

        return offspring

    def _repair_function(self, to_repair: list) -> None:
        """Attempt to repair a failed function by generating a repair prompt and sampling/evaluating it.

        The repaired function is created via LLM sampling and registered into the population
        using `_sample_evaluate_register`. Any exceptions are only printed in debug mode.

        Args:
            err_func: The errored QDFunction instance to repair (used for prompt/error context).
            idx: Index used for naming the repair operation.
        """
        print("Repairing")
        for i, err_func in enumerate(to_repair):
            try:
                repair_prompt = self._prompt_generator.get_repair_prompt(self._function_to_evolve, err_func)
                if self._debug_mode:
                    print(f"Repairing function:\n {str(err_func)}")
                # Use the same flow as initial sampling to create and register repaired function
                self._sample_evaluate_register(repair_prompt, f"repair_{i+1}")
            except Exception:
                if self._debug_mode:
                    traceback.print_exc()

    def _parse_flash_reflection(self, response: str) -> Tuple[str, str]:
        """Parse flash reflection response into analysis and experience."""
        try:
            # Look for Analysis and Experience sections
            analysis = ""
            experience = ""
            
            lines = response.split('\n')
            current_section = None
            
            for line in lines:
                line = line.strip()
                if '**Analysis:**' in line or 'Analysis:' in line:
                    current_section = 'analysis'
                    continue
                elif '**Experience:**' in line or 'Experience:' in line:
                    current_section = 'experience'
                    continue
                elif line.startswith('**') or line.startswith('##'):
                    current_section = None
                    continue
                
                if current_section == 'analysis' and line:
                    analysis += line + " "
                elif current_section == 'experience' and line:
                    experience += line + " "
            
            return analysis.strip(), experience.strip()
        except Exception:
            return "", ""
        

    def _continue_loop(self) -> bool:
        """Check if evolution should continue."""
        if self._max_sample_nums is not None and self._tot_sample_nums >= self._max_sample_nums:
            return False
        if self._max_generations is not None and self._generation >= self._max_generations:
            return False
        return True

    def _update_experiences(self):
        """Update experience lists based on performance."""
        # Use population statistics to detect Pareto front size changes
        stats = self._population.get_statistics()
        current_pareto = stats.get('pareto_count', 0)
        previous_pareto = getattr(self, '_previous_pareto', 0)

        experience = self._flash_memory.get("exp", "")
        if experience:
            # Good experience if Pareto front size increased
            if current_pareto > previous_pareto:
                self._good_experiences.append(experience)
            else:
                self._bad_experiences.append(experience)

        # Save for next comparison
        self._previous_pareto = current_pareto

    def run(self):
        """Run the QDEvo algorithm."""
        print("Starting QDEvo algorithm...")
        
        # Print operator configuration
        enabled_operators = []
        if self._use_crossover:
            enabled_operators.append("Crossover")
        if self._use_mutation:
            enabled_operators.append("Mutation")
        
        print(f"Enabled operators: {', '.join(enabled_operators) if enabled_operators else 'None'}")
        print(f"Survival selection method: {self._survival_method}")
        
        if not enabled_operators:
            raise ValueError("At least one operator (crossover or mutation) must be enabled for QDEvo to run.")
        
        if not self._resume_mode:
            # Initialize population
            self._init_population()
        
        # Main evolution loop
        while self._continue_loop():
            print(f"\n--- QDEvo Generation {self._generation} ---")
            print(f"Samples: {self._tot_sample_nums}/{self._max_sample_nums}")
            print(f"Population size: {len(self._population)}")
            
            # Check if we have enough valid individuals
            valid_individuals = self._population.get_valid_individuals()
            if len(valid_individuals) < 2:
                print("Not enough valid individuals for evolution")
                break
            
            # Flash reflection
            self._flash_reflection()
            
            # Comprehensive reflection
            self._comprehensive_reflection()


            # Evolutionary operations
            all_offspring = []
            
            # Crossover operator
            if self._use_crossover:
                if self._debug_mode:
                    print("Performing crossover operation...")
                crossover_offspring = self._crossover()
                all_offspring.extend(crossover_offspring)
                if self._debug_mode:
                    print(f"Crossover operation generated {len(crossover_offspring)} offspring")
            
            # Mutation operator
            if self._use_mutation:
                if self._debug_mode:
                    print("Performing mutation operation...")
                mutation_offspring = self._mutation()
                all_offspring.extend(mutation_offspring)
                if self._debug_mode:
                    print(f"Mutation operation generated {len(mutation_offspring)} offspring")
            
            # Show population before selection
            pre_selection_size = len(self._population)
            print(f"Population before selection: {pre_selection_size} individuals")
            
            # Repair previously errored functions before survival selection (if enabled)
            if self._use_repair:
                # operate on a snapshot and clear to avoid repeated attempts
                to_repair = list(self._error_functions)
                self._repair_function(to_repair)
            self._error_functions = []

            # Survival selection
            self._population.survival_selection(self._survival_method,[])
            
            # Show population after selection
            post_selection_size = len(self._population)
            print(f"Population after selection: {post_selection_size} individuals")
            
            # Update experiences
            self._update_experiences()
            
            # Log generation statistics
            if self._profiler and hasattr(self._profiler, 'register_population'):
                self._profiler.register_population(self._population)
            
            # Advance generation
            self._generation += 1
            self._population.next_generation()
            
            # Print generation summary
            stats = self._population.get_statistics()
            print(f"Size: {stats['size']}")
            print(f"Valid individuals: {stats['valid_count']}")
            print(f"pareto individuals: {stats['pareto_count']}")
            print(f"Best: {stats['best']}")
            print(f"fastest: {stats['fastest']}")
        
        # Finish
        print(f"\nQDEvo completed after {self._generation} generations")
        print(f"Total samples: {self._tot_sample_nums}")
        
        if self._profiler is not None:
            self._profiler.finish()

        # Release worker pools
        try:
            self._sampler_executor.shutdown(wait=True)
            self._evaluation_executor.shutdown(wait=True)
        except Exception:
            pass