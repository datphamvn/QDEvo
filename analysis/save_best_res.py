import json
import os
import csv

# Point each method at the sample dumps produced by your own runs. A QDEvo or
# baseline run writes these under:
#   example/<problem>/logs/<method>/<timestamp>_Problem_Method/samples/samples_1~<N>.json
# Replace the <problem>/<run> placeholders below with the run(s) you want to analyze.
algorithms = {
    "MEOH": ["../example/<problem>/logs/meoh/<run>_Problem_Method/samples/samples_1~200.json"],
    "NSGA2": ["../example/<problem>/logs/nsga2/<run>_Problem_Method/samples/samples_1~200.json"],
    "MOEAD": ["../example/<problem>/logs/moead/<run>_Problem_Method/samples/samples_1~200.json"],
    "QDEvo": ["../example/<problem>/logs/qdevo/<run>_Problem_Method/samples/samples_1~200.json"],
}

# Create the main result folder
os.makedirs("result", exist_ok=True)

best_results = []

for algo, filepaths in algorithms.items():
    all_samples = []

    # Determine problem name from the first path
    if not filepaths:
        continue
    first_path_parts = filepaths[0].split(os.sep)
    problem_name = None
    for i, part in enumerate(first_path_parts):
        if part == "example" and i + 1 < len(first_path_parts):
            problem_name = first_path_parts[i + 1]
            break
    if not problem_name:
        problem_name = "unknown_problem"

    # Create folder for this problem
    problem_folder = os.path.join("result", problem_name)
    os.makedirs(problem_folder, exist_ok=True)

    # Load all samples for this algorithm
    for path in filepaths:
        if not os.path.exists(path):
            print(f"⚠️ File not found: {path}")
            continue
        with open(path, 'r') as f:
            try:
                samples = json.load(f)
                all_samples.extend(samples)
            except json.JSONDecodeError:
                print(f"❌ Could not decode JSON in {path}")

    # Filter out samples with null or malformed score
    valid_samples = [
        s for s in all_samples
        if s.get("score") is not None and isinstance(s["score"], list) and len(s["score"]) == 2
    ]

    if not valid_samples:
        print(f"⚠️ No valid samples with score found for {algo}")
        continue

    # Select best by fitness (highest score[0])
    best_fitness_sample = max(valid_samples, key=lambda s: s["score"][0])
    # Select best by runtime (lowest score[1])
    best_runtime_sample = max(valid_samples, key=lambda s: s["score"][1])

    # Avoid saving duplicate files if best fitness == best runtime
    saved_files = set()
    for kind, sample in [("best_fitness", best_fitness_sample), ("best_runtime", best_runtime_sample)]:
        filename = os.path.join(problem_folder, f"{algo}_{kind}.py")
        if filename not in saved_files:
            with open(filename, "w", encoding="utf-8") as out:
                out.write(f"# Algorithm: {algo}\n")
                out.write(f"# Problem: {problem_name}\n")
                out.write(f"# Type: {kind}\n")
                out.write(f"# Score: {sample['score']}\n")
                out.write("# ---------------------------------------\n\n")
                out.write(sample["function"])
            print(f"✅ Saved {filename}")
            saved_files.add(filename)

    # Add results to summary
    best_results.append({
        "Algorithm": algo,
        "Problem": problem_name,
        "Best_Fitness_Score": best_fitness_sample["score"],
        "Best_Runtime_Score": best_runtime_sample["score"]
    })

# Write summary CSV
filepaths = algorithms["QDEvo"]
first_path_parts = filepaths[0].split(os.sep)
problem_name = None
for i, part in enumerate(first_path_parts):
    if part == "example" and i + 1 < len(first_path_parts):
        problem_name = first_path_parts[i + 1]
        break
if not problem_name:
    problem_name = "unknown_problem"

csv_file = os.path.join("result", problem_name, "summary.csv")
with open(csv_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "Algorithm", "Problem", "Best_Fitness_Score", "Best_Runtime_Score"
    ])
    writer.writeheader()
    for row in best_results:
        writer.writerow(row)

print(f"\n✅ Summary CSV saved to {csv_file}")

# Print summary
print("\nSummary of best heuristics:")
for row in best_results:
    print(f"\n=== {row['Algorithm']} ({row['Problem']}) ===")
    print(f"Best Fitness Score: {row['Best_Fitness_Score']}")
    print(f"Best Runtime Score: {row['Best_Runtime_Score']}")


def csv_to_markdown(csv_file_path, markdown_file_path=None):
    """
    Convert a CSV file to a Markdown-formatted table.
    
    Parameters:
    - csv_file_path: Path to the input CSV file.
    - markdown_file_path: Optional path to save the Markdown table. If None, prints to console.
    """
    with open(csv_file_path, newline='', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        rows = list(reader)

    if not rows:
        print("CSV is empty!")
        return

    # Determine column widths
    num_cols = len(rows[0])
    col_widths = [0] * num_cols
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(cell)))

    # Build Markdown table
    markdown_lines = []

    # Header row
    header = "| " + " | ".join(f"{cell.ljust(col_widths[i])}" for i, cell in enumerate(rows[0])) + " |"
    markdown_lines.append(header)

    # Separator row
    separator = "|-" + "-|-".join('-' * col_widths[i] for i in range(num_cols)) + "-|"
    markdown_lines.append(separator)

    # Data rows
    for row in rows[1:]:
        line = "| " + " | ".join(f"{str(cell).ljust(col_widths[i])}" for i, cell in enumerate(row)) + " |"
        markdown_lines.append(line)

    markdown_table = "\n".join(markdown_lines)

    if markdown_file_path:
        with open(markdown_file_path, 'w', encoding='utf-8') as f:
            f.write(markdown_table)
        print(f"Markdown table saved to {markdown_file_path}")
    else:
        print(markdown_table)

# Example usage:
output_path = os.path.join("result", problem_name, "summary.md")
csv_to_markdown(csv_file, output_path)
