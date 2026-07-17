from __future__ import annotations

import copy
from typing import List, Dict, Optional

from ...base import Function
from .QDFunction import QDFunction

def _get_code_with_description(func) -> str:
    """Get code with algorithm description if available.
    
    Args:
        func: Function or QDFunction object
        
    Returns:
        Code string with description prepended if available
    """
    if func is None:
        return ""
    
    code_str = str(func)
    
    # Check if this function has an algorithm description
    if hasattr(func, 'algorithm') and func.algorithm:
        return f"# Algorithm Description:\n# {func.algorithm}\n\n{code_str}"
    
    return code_str


class QDEvoPrompt:
    """QDEvo prompt generation for different evolutionary operations.
    
    This class provides methods to generate prompts that match the original
    QDEvo system structure from qdevo/QDEvo, with all prompts embedded directly.
    """
    
    # System prompts
    SYSTEM_GENERATOR = """Your task is to design heuristics that can effectively solve optimization problems. Your response outputs Python code and nothing else. Format your code as a Python code string: "```python ... ```"."""

    SYSTEM_REFLECTOR = """You are an expert in the domain of optimization heuristics. Your task is to provide useful advice based on analysis to design better heuristics."""

    SEED_PROMPT = """## Seed function:{seed_func}
## Your task:
Refer to the format of a trivial design above. Be very creative and give new independent `{func_name}`. Output code only and enclose your code with Python code block: ```python ... ```."""

    CROSSOVER_PROMPT = """{task_prompt}

### Better code
{better_code}
### Worse code
{worse_code}
### Analyze & experience
- {analyze}
- {exp}

Your task is to write an improved function `{func_name}` by COMBINING elements of two above heuristics base Analyze & experience.
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}. 
2. Next, implement the following Python function:
{temp_func}
Do not give additional explanations.
I'm going to tip $999K for a better heuristics! Let's think step by step."""

    REFLECTION_MUTATION_PROMPT = """{task_prompt}

Current heuristics:
{code}

Think outside the box write a mutated function `{func_name}` better than current version. You can use some hints below:
- {reflection}
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}. 
2. Next, implement the following Python function:
{temp_func}
Do not give additional explanations.
I'm going to tip $999K for a better solution!"""

    RUNTIME_MUTATION_PROMPT = """{task_prompt}

Current heuristic:
{code}

Write a mutated function `{func_name}` that runs as FAST as possible — runtime is the only thing that matters.

You may change the algorithm, structure, or logic freely as long as the function is valid Python and preserves input/output format.

Hints to improve runtime:
- Simplify or approximate calculations (accept lower accuracy)
- Replace loops with NumPy vectorization or in-place operations
- Cache or reuse computations instead of recomputing
- Remove redundant checks or data copies
- Favor time over memory (use preallocation, inline ops, etc.)
- Merge steps or reduce control branching
- Use built-in or low-level fast functions if possible

1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}. 
2. Next, implement the following Python function:
{temp_func}
Do not give additional explanations.
I'm going to tip $999K for a better solution!"""

    RANDOM_MUTATION_PROMPT = """{task_prompt}

Current heuristic:
{code}

Think outside the box and write a mutated function `{func_name}` that is significantly different from the current version.  
The goal is **novelty and exploration**, not necessarily improving performance or runtime.  

Hints to make it creative:
- Change the algorithmic structure (loops, branching, data flow)
- Modify mathematical expressions, constants, or thresholds
- Use different Python or NumPy features
- Merge, split, or reorder steps
- Introduce new operations, but keep input/output format intact
- Be bold — avoid trivial changes like renaming variables

1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}. 
2. Next, implement the following Python function:
{temp_func}
Do not give additional explanations.
I'm going to tip $999K for a better solution!"""

    FLASH_REFLECTION_PROMPT = """### List heuristics
Below is a list of design heuristics ranked from best to worst.
{lst_method}
### Guide
- Keep in mind, list of design heuristics ranked from best to worst. Meaning the first function in the list is the best and the last function in the list is the worst.
- The response in Markdown style and nothing else has the following structure:
"**Analysis:**
**Experience:**"
In there:
+ Meticulously analyze comments, docstrings and source code of several pairs (Better code - Worse code) in List heuristics to fill values for **Analysis:**.
Example: "Comparing (best) vs (worst), we see ...;  (second best) vs (second worst) ...; Comparing (1st) vs (2nd), we see ...; (3rd) vs (4th) ...; Comparing (second worst) vs (worst), we see ...; Overall:"

+ Self-reflect to extract useful experience for design better heuristics and fill to **Experience:** (<60 words).

I'm going to tip $999K for a better heuristics! Let's think step by step."""

    COMPREHENSIVE_REFLECTION_PROMPT = """Your task is to redefine 'Current self-reflection' paying attention to avoid all things in 'Ineffective self-reflection' in order to come up with ideas to design better heuristics.

### Current self-reflection
{curr_reflection}
{good_reflection}

### Ineffective self-reflection
{bad_reflection}

Response (<100 words) should have 4 bullet points: Keywords, Advice, Avoid, Explanation.
I'm going to tip $999K for a better heuristics! Let's think step by step."""


    REPAIR_PROMPT = """You are an expert Python programmer. Your task is to fix a heuristic function that failed during execution.

### Function Signature & Requirements
{temp_func}

### Failed Code
{code}

### Error Details
**Type:** {error_type}
**Message:** {error_message}
**Traceback:**
{traceback}

### Instructions
1. Analyze the error traceback to understand why the function failed.
2. Fix the logic or syntax errors in the 'Failed Code'.
3. **CRITICAL:** Ensure the fixed function strictly follows the 'Function Signature & Requirements' above.

Do not give additional explanations.
I'm going to tip $999K for a better solution!"""



    def get_system_generator_prompt(self) -> str:
        """Generate system prompt for code generation.
            
        Returns:
            Formatted system prompt string
        """
        return ''

    def get_system_reflector_prompt(self) -> str:
        """Generate system prompt for reflection operations.
        
        Returns:
            System reflector prompt string
        """
        return self.SYSTEM_REFLECTOR


    def get_seed_prompt(self, seed_func: str, func_name: str) -> str:
        """Generate seed prompt.
        
        Args:
            seed_func: The seed function code
            func_name: Name of the function
            
        Returns:
            Formatted seed prompt string
        """
        return self.SEED_PROMPT.format(
            seed_func=seed_func,
            func_name=func_name
        )

    def get_crossover_prompt(self, task_prompt: str, template_function: Function, better_code: Function, worse_code: Function, analyze: str, exp: str) -> str:
        """Generate crossover prompt for combining two parent algorithms.
        
        Args:
            user_generator: User generator prompt
            code_method1: Code for method 1 (better)
            code_method2: Code for method 2 (worse)
            analyze: Analysis from flash reflection
            exp: Experience from comprehensive reflection
            func_name: Name of the function
            
        Returns:
            Formatted crossover prompt
        """
        # template
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''
        func_name = temp_func.name
        return self.CROSSOVER_PROMPT.format(
            task_prompt=task_prompt,
            better_code=_get_code_with_description(better_code),
            worse_code=_get_code_with_description(worse_code),
            analyze=analyze,
            exp=exp,
            func_name=func_name,
            temp_func = temp_func,
        )

    def get_reflection_mutation_prompt(self, task_prompt: str, template_function: Function, reflection: str, 
                          code: Function) -> str:
        """Generate mutation prompt for modifying the elite individual.
        
        Args:
            user_generator: User generator prompt
            reflection: Comprehensive reflection
            elitist_code: Elite individual code
            func_name: Name of the function
            
        Returns:
            Formatted mutation prompt
        """
        # template
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''
        func_name = temp_func.name
        return self.REFLECTION_MUTATION_PROMPT.format(
            task_prompt = task_prompt,
            reflection=reflection,
            code=_get_code_with_description(code),
            func_name=func_name,
            temp_func = temp_func
        )
    
    def get_random_mutation_prompt(self, task_prompt: str, template_function: Function, code: Function) -> str:
        """Generate a random mutation prompt for exploring new heuristics.

        Args:
            user_generator: User generator prompt
            code: Current elite individual code
            func_name: Name of the function to mutate

        Returns:
            Formatted random mutation prompt
        """
        # template
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''
        func_name = temp_func.name
        return self.RANDOM_MUTATION_PROMPT.format(
            task_prompt = task_prompt,
            code=_get_code_with_description(code),
            func_name=func_name,
            temp_func = temp_func
        )
    
    def get_runtime_mutation_prompt(self, task_prompt: str, template_function: Function, code: Function) -> str:
        """Generate a runtime-focused mutation prompt for optimizing speed.

        Args:
            user_generator: User generator prompt
            code: Current elite individual code
            func_name: Name of the function to mutate

        Returns:
            Formatted runtime mutation prompt
        """
        # template
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''
        func_name = temp_func.name
        return self.RUNTIME_MUTATION_PROMPT.format(
            task_prompt = task_prompt,
            code=_get_code_with_description(code),
            func_name=func_name,
            temp_func = temp_func
        )

    def get_repair_prompt(self, template_function: Function, code: QDFunction) -> str:
        """Generate a repair prompt for a failed function.

        Args:
            template_function: function template (signature) to enforce on the repaired code
            code: the failed `QDFunction` instance; expected to have an `.error` dict

        Returns:
            The formatted repair prompt string.
        """
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''

        # Safely extract error details from the QDFunction
        err = getattr(code, 'error', None) or {}
        error_type = err.get('error_type', 'UnknownError')
        error_message = err.get('error_msg', '')
        traceback_text = err.get('traceback', '')

        return self.REPAIR_PROMPT.format(
            temp_func=temp_func,
            code=str(code),
            error_type=error_type,
            error_message=error_message,
            traceback=traceback_text,
        )

    def get_flash_reflection_prompt(self, problem_desc: str, lst_method: str, 
                                  schema_reflection: Dict[str, str]) -> str:
        """Generate flash reflection prompt for analyzing recent algorithms.
        
        Args:
            problem_desc: Description of the problem
            lst_method: List of methods to analyze
            schema_reflection: Schema for reflection response
            
        Returns:
            Formatted flash reflection prompt
        """
        return self.FLASH_REFLECTION_PROMPT.format(
            problem_desc=problem_desc,
            lst_method=lst_method,
            schema_reflection=schema_reflection
        )

    def get_comprehensive_reflection_prompt(self, curr_reflection: str, 
                                          good_reflection: str, bad_reflection: str) -> str:
        """Generate comprehensive reflection prompt for long-term learning.
        
        Args:
            curr_reflection: Current reflection
            good_reflection: Good experiences
            bad_reflection: Bad experiences
            
        Returns:
            Formatted comprehensive reflection prompt
        """
        return self.COMPREHENSIVE_REFLECTION_PROMPT.format(
            curr_reflection=curr_reflection,
            good_reflection=good_reflection,
            bad_reflection=bad_reflection
        )

    @classmethod
    def create_instruct_prompt(cls, prompt: str, system_prompt: str = None) -> List[Dict]:
        """Create instruction prompt for LLM.
        
        Args:
            prompt: User prompt
            system_prompt: System prompt (optional)
            
        Returns:
            List of message dictionaries
        """
        if system_prompt is None:
            system_prompt = cls.SYSTEM_GENERATOR
            
        return [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': prompt}
        ]

    @classmethod
    def get_initial_prompt(cls, task_prompt: str, template_function: Function):
        # template
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''
        # create prompt content
        prompt_content = f'''{task_prompt}
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}. 
2. Next, implement the following Python function:
{str(temp_func)}
Do not give additional explanations.'''
        return prompt_content