import sys
import os
import argparse

sys.path.append('../../')  # This is for finding all the modules

from llm4ad.task.optimization.online_bin_packing import OBPEvaluation
from llm4ad.task.optimization.online_bin_packing_2O  import OBP_2O_Evaluation
from llm4ad.task.optimization.tsp_construct import TSPEvaluation
from llm4ad.task.real_world.egraph_extraction import EGraphExtractionEvaluation
from llm4ad.tools.llm.llm_api_https import HttpsApi
from llm4ad.tools.llm.llm_api_openai import OpenAIAPI
from llm4ad.method.hsevo import HSEvo
from llm4ad.method.meoh import MEoH
from llm4ad.method.moead import MOEAD
from llm4ad.tools.profiler import ProfilerBase


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keys", type=str, required=False, default=None, help="(deprecated) LLM key now read from OPENAI_API_KEY env var")
    args = parser.parse_args()
    
    llm = OpenAIAPI(base_url=os.environ.get('OPENAI_BASE_URL') or None,
                    api_key=os.environ.get('OPENAI_API_KEY', ''),
                    model=os.environ.get('OPENAI_MODEL', ''),
                    timeout=60)

    task = EGraphExtractionEvaluation(timeout_seconds=60)

    method = MOEAD(llm=llm,
                profiler=ProfilerBase(log_dir='logs/moead', log_style='simple', num_objs=2),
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
