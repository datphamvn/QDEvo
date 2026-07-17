from pymoo.indicators.igd import IGD
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
import os
# from utils import read_score_from_path



def calculate_igd_from_path(json_path: str, true_pf_approx: np.ndarray) -> dict:
    print(f"Pareto front: {true_pf_approx}")
    F_hist = read_score_from_path(json_path)
    F_hist = np.array(F_hist)

    # target_evals = list(range(0, 201, 10))
    target_evals = list(range(0, 290, 10))

    igd_at_targets = {}
    metric = IGD(true_pf_approx, zero_to_one=True)

    archive = []
    for target in target_evals:
        archive.extend(F_hist[:target+1])
        nd_idx = NonDominatedSorting().do(np.array(archive), only_non_dominated_front=True)
        P = np.array(archive)[nd_idx]
        igd_at_targets[target] = metric.do(P)


    return igd_at_targets


def aggregate_igd_curves(json_paths: list[str], true_pf_approx: np.ndarray):
   
    all_curves = []

    for path in json_paths:
        igd_at_targets = calculate_igd_from_path(path, true_pf_approx)
        all_curves.append(igd_at_targets)

    # Align evaluations across runs
    eval_points = sorted(set().union(*[curve.keys() for curve in all_curves]))
    all_arrays = []

    for curve in all_curves:
        arr = [curve.get(ev, np.nan) for ev in eval_points]
        all_arrays.append(arr)

    all_arrays = np.array(all_arrays)  # shape (n_runs, n_points)

    mean_curve = np.nanmean(all_arrays, axis=0)
    std_curve = np.nanstd(all_arrays, axis=0)

    return eval_points, mean_curve, std_curve


def compare_igd_curves_multi(algorithms: dict, true_pf_approx: np.ndarray):
    plt.figure(figsize=(7, 5))
    last_igd_results = {}

    for label, paths in algorithms.items():
        evals, mean_curve, std_curve = aggregate_igd_curves(paths, true_pf_approx)

        if mean_curve is None or np.all(np.isnan(mean_curve)):
            print(f"⚠️ Skipping {label}: no valid IGD data")
            continue
        plt.plot(evals, mean_curve, marker="o", label=label)
        plt.fill_between(evals, mean_curve-std_curve, mean_curve+std_curve, alpha=0.2)
        last_igd_results[label] = mean_curve[-1]
    
    plt.xlabel("Function Evaluations")
    plt.ylabel("IGD")
    plt.ylim(0, 1)
    
    file_path = algorithms["MEOH"][0]
    norm_path = os.path.normpath(file_path)
    parts = norm_path.split(os.sep)

    try:
        idx = parts.index('example')
        problem_name = parts[idx + 1]
        print(problem_name)
    except (ValueError, IndexError):
        print("Could not extract problem name")

    plt.title(f"IGD Comparison (Mean ± Std across runs) for {problem_name}")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.show()

    return last_igd_results

def read_score_from_path(json_data: str) -> list[list[float, float]]:
    skip_item_num = 0
    with open(json_data, "r") as f:
        data = json.load(f)
    scores = []
    for item in data:
        if 'score' in item and isinstance(item['score'], list) and len(item['score']) == 2:
            negated_score = [-s for s in item['score']]
            scores.append(negated_score)
        else:
            skip_item_num += 1
            print(f"Warning: Skipping item due to invalid 'score'. Item: {item['sample_order']}, {item['score']}")
            # scores.append(None)
    print(f"Skip item numbers: {skip_item_num}")
    return scores