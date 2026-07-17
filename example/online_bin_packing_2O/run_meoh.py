import sys
import os

# Get the directory of this script
current_dir = os.path.dirname(os.path.abspath(__file__))

# Calculate the project root
project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))

# Add project root to sys.path
if project_root not in sys.path:
    sys.path.insert(0, project_root)  # insert at front to prioritize

from llm4ad.task.optimization.online_bin_packing_2O import OBP_2O_Evaluation
from llm4ad.tools.llm.llm_api_https import HttpsApi
from llm4ad.tools.llm.llm_api_openai import OpenAIAPI
from llm4ad.method.meoh import MEoH
from llm4ad.tools.profiler import ProfilerBase


def main():
    llm = OpenAIAPI(base_url=os.environ.get('OPENAI_BASE_URL') or None,
                    api_key=os.environ.get('OPENAI_API_KEY', ''),
                    model=os.environ.get('OPENAI_MODEL', ''),
                    timeout=60)

    task = OBP_2O_Evaluation()

    method = MEoH(llm=llm,
                 profiler=ProfilerBase(log_dir='logs/meoh', log_style='complex', num_objs=2),
                 evaluation=task,
                 max_sample_nums=300,
                 max_generations=100,
                 pop_size=10,
                 selection_num=2,
                 use_e2_operator= True,
                 use_m1_operator= True,
                 use_m2_operator= True,
                 debug_mode= False)
    
    method.run()


if __name__ == '__main__':
    main()
