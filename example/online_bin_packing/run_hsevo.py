import sys
import os

sys.path.append('../../')  # This is for finding all the modules

from llm4ad.task.optimization.online_bin_packing import OBPEvaluation
from llm4ad.tools.llm.llm_api_https import HttpsApi
from llm4ad.tools.llm.llm_api_openai import OpenAIAPI
from llm4ad.method.hsevo import HSEvo
from llm4ad.tools.profiler import ProfilerBase


def main():

    # llm = HttpsApi(host='',  # your host endpoint, e.g., 'api.example.com', 'api.example.com'
    #                key='',  # your key, e.g., 'sk-abcdefghijklmn'
    #                model='',  # your llm, e.g., 'your-model'
    #                timeout=60)
    
    llm = OpenAIAPI(base_url=os.environ.get('OPENAI_BASE_URL') or None,
                    api_key=os.environ.get('OPENAI_API_KEY', ''),
                    model=os.environ.get('OPENAI_MODEL', ''),
                    timeout=60)

    task = OBPEvaluation(timeout_seconds=60)

    # Define a seed function for online bin packing
    seed_function = '''
def priority_v1(item: float, bins: np.ndarray) -> np.ndarray:
    """
    Best Fit Decreasing (BFD) heuristic for online bin packing.
    Prioritizes bins with the least remaining capacity that can still fit the item.
    
    Args:
        item: Size of item to be added to the bin.
        bins: Array of remaining capacities for each bin.
        
    Returns:
        Array of same size as bins with priority score of each bin.
    """
    # Calculate remaining space after placing the item
    remaining_space = bins - item
    
    # Prioritize bins with smallest remaining space (tightest fit)
    # Use negative values so smaller remaining space gets higher priority
    priorities = -remaining_space
    
    return priorities
'''

    method = HSEvo(llm=llm,
                    profiler=ProfilerBase(log_dir='logs/hsevo', log_style='simple'),
                    evaluation=task,
                    max_sample_nums=20,
                    max_generations=10,
                    pop_size=10,
                    init_pop_size=10,
                    selection_num=2,
                    mutation_rate=0.5,
                    # Harmony search parameters
                    hm_size=5,
                    hmcr=0.7,
                    par=0.5,
                    bandwidth=0.2,
                    max_iter_hs=5,
                    # Evolution parameters
                    seed_func=seed_function,
                    eval_seed_func=True,
                    use_crossover=True,
                    use_mutation=True,
                    use_harmony_search=True,
                    flash_reflection=True,
                    comprehensive_reflection=True,
                    # Execution parameters
                    num_samplers=1,
                    num_evaluators=1,
                    temperature=1,
                    timeout=60,
                    debug_mode=False)

    method.run()


if __name__ == '__main__':
    main()
