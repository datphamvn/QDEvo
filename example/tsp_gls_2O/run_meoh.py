import sys
import os

# Get the directory of this script
current_dir = os.path.dirname(os.path.abspath(__file__))

# Calculate the project root
project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))

# Add project root to sys.path
if project_root not in sys.path:
    sys.path.insert(0, project_root)  # insert at front to prioritize

from llm4ad.task.optimization.tsp_gls_2O import TSP_GLS_2O_Evaluation
from llm4ad.tools.llm.llm_api_https import HttpsApi
from llm4ad.tools.llm.llm_api_openai import OpenAIAPI
from llm4ad.method.hsevo import HSEvo
from llm4ad.method.meoh import MEoH
from llm4ad.tools.profiler import ProfilerBase


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keys", type=str, required=False, default=None, help="(deprecated) LLM key now read from OPENAI_API_KEY env var")
    args = parser.parse_args()
    
    llm = OpenAIAPI(base_url=os.environ.get('OPENAI_BASE_URL') or None,
                    api_key=os.environ.get('OPENAI_API_KEY', ''),
                    model=os.environ.get('OPENAI_MODEL', ''),
                    timeout=60)

    task = TSP_GLS_2O_Evaluation(timeout_seconds=60)

    method = MEoH(llm=llm,
                profiler=ProfilerBase(log_dir='logs/meoh', log_style='simple', num_objs=2),
                evaluation=task,
                max_sample_nums=300,
                max_generations=100,
                pop_size=30,
                num_samplers=1,
                num_evaluators=1,
                selection_num=2)
    
    method.run()


if __name__ == '__main__':
    main()
