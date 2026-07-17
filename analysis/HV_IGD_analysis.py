from HV_func_eval import calculate_hv_progression
from IGD_func_eval import compare_igd_curves_multi
from utils import calculate_true_pareto_front
import sys
import os
import pandas as pd
sys.path.append('..')

METRIC = "hv"  # "hv" or "igd"

# Approximate the reference Pareto front from the logs of all methods on one problem.
# Point these at your own run directories under example/<problem>/logs/<method>.
true_pf_approx = calculate_true_pareto_front([
    "../example/<problem>/logs/meoh",
    "../example/<problem>/logs/moead",
    "../example/<problem>/logs/nsga2",
    "../example/<problem>/logs/qdevo",
])

# Point each method at the sample dumps produced by your own runs. A QDEvo or
# baseline run writes these under:
#   example/<problem>/logs/<method>/<timestamp>_Problem_Method/samples/samples_1~<N>.json
# Replace the <problem>/<run> placeholders below with the run(s) you want to analyze.
algorithms = {
    "MEOH": ["../example/<problem>/logs/meoh/<run>_Problem_Method/samples/samples_1~300.json"],
    "NSGA2": ["../example/<problem>/logs/nsga2/<run>_Problem_Method/samples/samples_1~300.json"],
    "MOEAD": ["../example/<problem>/logs/moead/<run>_Problem_Method/samples/samples_1~300.json"],
    "QDEvo": ["../example/<problem>/logs/qdevo/<run>_Problem_Method/samples/samples_1~300.json"],
}

if METRIC == 'hv':
    last_hv_results = calculate_hv_progression(algorithms, batch_size=10)
    print(last_hv_results)
    
    fp = algorithms["QDEvo"][0]
    norm_path = os.path.normpath(fp)
    parts = norm_path.split(os.sep)

    try:
        idx_ = parts.index('example')
        problem_name = parts[idx_ + 1]
        print(problem_name)
    except (ValueError, IndexError):
        print("Could not extract problem name")
    hv_df = pd.DataFrame(list(last_hv_results.items()), columns=["Algorithm", "Last_HV"])
    output_file = f"outputs/hv_results_{problem_name}.csv"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    hv_df.to_csv(output_file, index=False)

elif METRIC == "igd":
    last_igd_results = compare_igd_curves_multi(algorithms, true_pf_approx)
    print(last_igd_results)
    
    fp = algorithms["QDEvo"][0]
    norm_path = os.path.normpath(fp)
    parts = norm_path.split(os.sep)

    try:
        idx_ = parts.index('example')
        problem_name = parts[idx_ + 1]
        print(problem_name)
    except (ValueError, IndexError):
        print("Could not extract problem name")
    igd_df = pd.DataFrame(list(last_igd_results.items()), columns=["Algorithm", "Last_IGD"])
    output_file = f"outputs/igd_results_{problem_name}.csv"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    igd_df.to_csv(output_file, index=False)
