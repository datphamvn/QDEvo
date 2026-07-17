import sys
import os

# Get the directory of this script
current_dir = os.path.dirname(os.path.abspath(__file__))

# Calculate the project root
project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))

# Add project root to sys.path
if project_root not in sys.path:
    sys.path.insert(0, project_root)  # insert at front to prioritize

# Now imports should work
from llm4ad.task.optimization.online_bin_packing_2O import OBP_2O_Evaluation
from llm4ad.tools.llm.llm_api_openai import OpenAIAPI
from llm4ad.method.qdevo import QDEvo
from llm4ad.tools.profiler import ProfilerBase
from llm4ad.tools.embedding.EmbeddingsApi import EmbeddingsApi



def main():
    # LLM config comes from env vars: OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL
    llm = OpenAIAPI(base_url=os.environ.get('OPENAI_BASE_URL') or None,
                    api_key=os.environ.get('OPENAI_API_KEY', ''),
                    model=os.environ.get('OPENAI_MODEL', ''),
                    timeout=60)

    task = OBP_2O_Evaluation()
    
    emb = EmbeddingsApi(api_key=os.environ.get('EMBEDDING_API_KEY') or os.environ.get('OPENAI_API_KEY', ''),
                        api_base=os.environ.get('EMBEDDING_BASE_URL') or os.environ.get('OPENAI_BASE_URL', ''),
                        model=os.environ.get('EMBEDDING_MODEL', ''),
                        timeout=60)


    method = QDEvo(
        llm=llm,
        embedder=emb,
        # Concurrency: number of parallel LLM samplers / program evaluators.
        num_samplers=int(os.environ.get('NUM_SAMPLERS', '1')),
        num_evaluators=int(os.environ.get('NUM_EVALUATORS', '1')),
        profiler=ProfilerBase(log_dir='logs/qdevo', log_style='complex', num_objs=2),
        evaluation=task,
        max_sample_nums=300,
        max_generations=100,
        init_pop_size=10,
        selection_num=2,
        mutation_rate=0.5,
        # Evolution parameters
        use_crossover=True,
        use_mutation=True,
        use_mutation_random=True,
        use_mutation_reflection=True,
        use_mutation_runtime=True,
        flash_reflection=True,
        comprehensive_reflection=True,
        use_repair=False,
        # Execution parameters
        debug_mode=False,
    )
    
    method.run()

if __name__ == '__main__':
    main()
