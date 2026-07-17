import numpy as np
import matplotlib.pyplot as plt
import json
from utils import read_score_from_path
from pymoo.indicators.hv import Hypervolume
import os


def calculate_hv_progression(algorithms, batch_size=10, visualize=True):
    all_valid_points = []
    last_hv_results = {}

    for algo, files in algorithms.items():
        for file_path in files:
            raw_scores = read_score_from_path(file_path)  # May contain None
            if not raw_scores:
                continue
            # Extract only valid (non-None) score pairs
            valid_in_file = [s for s in raw_scores if s is not None]
            all_valid_points.extend(valid_in_file)

    if not all_valid_points:
        raise ValueError("No valid scores found in any file.")

    all_F_global = np.array(all_valid_points)  # Shape: (N_total_valid, 2)
    z_ideal = all_F_global.min(axis=0)
    z_nadir = all_F_global.max(axis=0)
    
    z_ideal = all_F_global.min(axis=0)
    z_nadir = all_F_global.max(axis=0)
    print(f"Z_ideal: {z_ideal}, z_nadir: {z_nadir}")

    ref_point = [1.1, 1.1]

    plt.figure(figsize=(8, 5))

  
    for algo, files in algorithms.items():
        hv_runs = []

        # for file_path in files:
        #     F = read_score_from_path(file_path)
        #     if len(F) == 0:
        #         continue

        #     metric = Hypervolume(
        #         ref_point=ref_point,
        #         norm_ref_point=False,
        #         zero_to_one=True,
        #         ideal=z_ideal,
        #         nadir=z_nadir
        #     )

        #     hv_values = []
        #     for end in range(batch_size, len(F) + 1, batch_size):
        #         F_subset = np.array(F[:end], dtype=float)
        #         hv = metric(F_subset)
        #         hv_values.append(hv)

        #     hv_runs.append(hv_values)

        for file_path in files:
            raw_scores = read_score_from_path(file_path)  # includes None for invalid
            if not raw_scores:  # empty file
                continue

            metric = Hypervolume(
                ref_point=ref_point,
                norm_ref_point=False,
                zero_to_one=True,
                ideal=z_ideal,
                nadir=z_nadir
            )

            hv_values = []
            # We'll compute HV at every `batch_size` *attempted* samples
            for end in range(batch_size, len(raw_scores) + 1, batch_size):
                # Take first `end` attempted samples
                batch_raw = raw_scores[:end]
                # Filter out None values
                F_subset = [s for s in batch_raw if s is not None]

                if len(F_subset) == 0:
                    # No valid points → HV = 0 (or you could skip, but better to keep alignment)
                    hv = 0.0
                else:
                    F_subset = np.array(F_subset, dtype=float)
                    hv = metric(F_subset)
                hv_values.append(hv)

            hv_runs.append(hv_values)

        if not hv_runs:
            continue

        # Align runs to same length
        min_len = min(len(run) for run in hv_runs)
        hv_runs = [run[:min_len] for run in hv_runs]

        hv_array = np.array(hv_runs)   # shape: (n_runs, n_batches)
        mean_hv = hv_array.mean(axis=0)
        std_hv = hv_array.std(axis=0)
        
        last_hv_results[algo] = mean_hv[-1]

        batches = np.arange(1, len(mean_hv) + 1) * batch_size

        plt.plot(batches, mean_hv, marker='o', label=algo)
        plt.fill_between(batches, mean_hv - std_hv, mean_hv + std_hv, alpha=0.2)
        
        print("done algo:", algo)

    if visualize:
        plt.xlabel(f"Number of Samples (batch size = {batch_size})")
        plt.ylabel("Hypervolume (HV)")
        
        file_path = algorithms["MEOH"][0]
        norm_path = os.path.normpath(file_path)
        parts = norm_path.split(os.sep)

        try:
            idx = parts.index('example')
            problem_name = parts[idx + 1]
            print(problem_name)
        except (ValueError, IndexError):
            print("Could not extract problem name")
        
        plt.title(f"HV Progression per Algorithm (Mean ± Std) for {problem_name}")
        plt.grid(True)
        plt.legend()
        
        # plt.ylim(1.1, 1.2)
        
        plt.tight_layout()
        plt.show()
    
    return last_hv_results

