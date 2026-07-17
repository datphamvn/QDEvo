import json
import numpy as np
import matplotlib.pyplot as plt
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from utils import find_pareto_front_from_scores
from pathlib import Path
import pandas as pd
import os

def compare_pareto_from_algorithms(file_dict: dict[str, list[str]], show_global=True):
    """
    Compare Pareto fronts from multiple algorithms, showing both local and global PF analysis.
    Also outputs a CSV file with contribution analysis.
    """
    
    fp = file_dict["MEOH"][0]
    norm_path = os.path.normpath(fp)
    parts = norm_path.split(os.sep)

    try:
        idx_ = parts.index('example')
        problem_name = parts[idx_ + 1]
        print(problem_name)
    except (ValueError, IndexError):
        print("Could not extract problem name")

    plt.figure(figsize=(12, 10))
    algo_fronts = {}
    all_scores = []
    all_algo_labels = []

    print("\n======================")
    print("🔍 LOCAL PARETO ANALYSIS")
    print("======================")

    # === Step 1: Find local Pareto fronts for each algorithm ===
    for algo, file_list in file_dict.items():
        algo_scores = []

        for file_path in file_list:
            scores = read_score_from_path(file_path)
            # Filter out None values to ensure clean data
            scores = [score for score in scores if score is not None]
            if len(scores) == 0:
                continue
            algo_scores.extend(scores)

        if len(algo_scores) == 0:
            print(f"⚠️  Warning: No valid scores found for {algo}")
            continue

        algo_scores = np.array(algo_scores, dtype=float)
        
        # Get local Pareto front for this algorithm
        nd_idx = NonDominatedSorting().do(algo_scores, only_non_dominated_front=True)
        pareto_front = algo_scores[nd_idx]
        algo_fronts[algo] = pareto_front

        # Print detailed analysis
        print(f"\n📊 Algorithm: {algo}")
        print(f"  Total solutions collected: {len(algo_scores)}")
        print(f"  Pareto-optimal points found: {len(pareto_front)}")
        print("  Pareto front points (objective_1, objective_2):")
        for i, point in enumerate(pareto_front):
            print(f"    {i+1:2d}: [{point[0]:.6f}, {point[1]:.6f}]")

        # Plot local Pareto front
        plt.scatter(
            pareto_front[:, 0],
            pareto_front[:, 1],
            label=f"{algo} (local PF)",
            s=150,
            alpha=1
        )

        # Keep for global PF computation
        all_scores.append(algo_scores)
        all_algo_labels.extend([algo] * len(algo_scores))

    if not all_scores:
        raise ValueError("❌ No valid data found across algorithms.")

    # === Step 2: Global Pareto front ===
    if show_global:
        print("\n======================")
        print("🌍 GLOBAL PARETO ANALYSIS")
        print("======================")

        all_scores_combined = np.vstack(all_scores)
        
        # Create mapping of where each algorithm's data starts and ends
        algo_ranges = {}
        start_idx = 0
        for algo, scores_array in zip(file_dict.keys(), all_scores):
            end_idx = start_idx + len(scores_array)
            algo_ranges[algo] = (start_idx, end_idx)
            start_idx = end_idx

        # Get global Pareto front
        nd_idx = NonDominatedSorting().do(all_scores_combined, only_non_dominated_front=True)
        global_pf = all_scores_combined[nd_idx]

        # Count contributions from each algorithm to global PF
        contribution_count = {algo: 0 for algo in file_dict.keys()}
        contribution_points = {algo: [] for algo in file_dict.keys()}
        contribution_details = []  # For CSV output

        # For each point in global PF, find which algorithm it came from
        for point in global_pf:
            found = False
            for algo, (start_idx, end_idx) in algo_ranges.items():
                algo_scores_range = all_scores_combined[start_idx:end_idx]
                for algo_point in algo_scores_range:
                    if np.allclose(point, algo_point, atol=1e-8):
                        contribution_count[algo] += 1
                        contribution_points[algo].append(point.copy())  # copy to avoid reference issues
                        
                        # Add to CSV details
                        contribution_details.append({
                            'Algorithm': algo,
                            'Point_Index': len(contribution_details) + 1,
                            'Objective_1': point[0],
                            'Objective_2': point[1]
                        })
                        found = True
                        break
                if found:
                    break

        print(f"  Total global Pareto-optimal points: {len(global_pf)}")
        print("  Global Pareto front points:")
        for i, point in enumerate(global_pf):
            print(f"    {i+1:2d}: [{point[0]:.6f}, {point[1]:.6f}]")

        print("\n  🌟 Contribution Summary:")
        for algo, count in contribution_count.items():
            print(f"    {algo:<15}: {count:2d} points")
            if count > 0 and algo in contribution_points:
                for p in contribution_points[algo]:
                    print(f"       ↳ [{p[0]:.6f}, {p[1]:.6f}]")

        # Output contribution analysis to CSV
        if contribution_details:
            df = pd.DataFrame(contribution_details)
            
            # Add summary statistics
            summary_data = []
            for algo, count in contribution_count.items():
                summary_data.append({
                    'Algorithm': algo,
                    'Contribution_Count': count,
                    'Percentage': f"{(count/len(global_pf)*100):.2f}%"
                })
            
            summary_df = pd.DataFrame(summary_data)

            output_csv = f"pareto_contribution_analysis_{problem_name}.csv"

            # Write to CSV
            summary_df.to_csv(output_csv, index=False)
            
            print(f"\n📊 Contribution analysis saved to: {output_csv}")

        # Plot global Pareto front
        plt.scatter(
            global_pf[:, 0],
            global_pf[:, 1],
            color="black",
            s=120,
            marker="*",
            label="Global Pareto Front",
            edgecolor="white",
            linewidth=1.2
        )

    # === Step 3: Plot settings ===
    plt.xlabel("Fitness score (positive, minimize)")
    plt.ylabel("Runtime (positive, minimize)")
    plt.title(f"Pareto Front Comparison Across Algorithms for {problem_name}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    return contribution_count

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
            print(f"Warning: Skipping item due to invalid 'score'. Item: {item.get('sample_order', 'unknown')}, {item.get('score', 'missing')}")
            # Skip invalid items entirely, don't append None
            continue
    print(f"Skip item numbers: {skip_item_num}")
    return scores


# Remove the redundant find_pareto_front_from_scores function
# It's not needed since you're using NonDominatedSorting directly in the main function

if __name__ == "__main__":
    # Point each method at the sample dumps produced by your own runs. A QDEvo or
    # baseline run writes these under:
    #   example/<problem>/logs/<method>/<timestamp>_Problem_Method/samples/samples_1~<N>.json
    # Replace the <problem>/<run> placeholders below with the run(s) you want to analyze.
    file_dict = {
        "MEOH": ["../example/<problem>/logs/meoh/<run>_Problem_Method/samples/samples_1~200.json"],
        "MOEAD": ["../example/<problem>/logs/moead/<run>_Problem_Method/samples/samples_1~200.json"],
        "QDEvo": ["../example/<problem>/logs/qdevo/<run>_Problem_Method/samples/samples_1~200.json"],
    }

    compare_pareto_from_algorithms(file_dict=file_dict)
