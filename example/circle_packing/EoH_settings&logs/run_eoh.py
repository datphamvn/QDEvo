import sys

sys.path.append('../../')  # This is for finding all the modules

from evaluation import CirclePackingEvaluation
from llm4ad.tools.llm.llm_api_https import HttpsApi
from llm4ad.method.eoh import EoH,EoHProfiler
from llm4ad.tools.profiler import ProfilerBase


def main():
    llm = HttpsApi(host='api.example.com',  # your host endpoint, e.g., 'api.example.com', 'api.example.com'
                   key='sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx',  # your key, e.g., 'sk-abcdefghijklmn'
                   model='your-model',  # your llm, e.g., 'your-model'
                   timeout=120)

    task = CirclePackingEvaluation(timeout_seconds=1200)  # local

    method = EoH(llm=llm,
                 profiler=EoHProfiler(log_dir='logs/eohseed', log_style='simple'),
                 evaluation=task,
                 max_sample_nums=15000,
                 max_generations=10000,
                 pop_size=32,
                 num_samplers=32,
                 num_evaluators=32,
                 debug_mode=False)

    method.run()


if __name__ == '__main__':
    main()
