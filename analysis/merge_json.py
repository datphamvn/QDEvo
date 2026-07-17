import json

# Point each method at the sample dumps produced by your own runs. A QDEvo or
# baseline run writes these under:
#   example/<problem>/logs/<method>/<timestamp>_Problem_Method/samples/samples_1~<N>.json
# Replace the <problem>/<run> placeholders below with the run(s) you want to analyze.
algorithms = {
    "MEOH": ["../example/<problem>/logs/meoh/<run>_Problem_Method/samples/samples_1~200.json"],
    "MOEAD": ["../example/<problem>/logs/moead/<run>_Problem_Method/samples/samples_1~200.json"],
    "QDEvo": ["../example/<problem>/logs/qdevo/<run>_Problem_Method/samples/samples_1~200.json"],
}

for key, values in algorithms.items():
    for first_file in values:
        second_file = first_file.replace("samples_1~200.json", "samples_201~400.json")
        with open(first_file, "r") as f1, open(second_file, "r") as f2:
            data1 = json.load(f1)
            data2 = json.load(f2)
            merged_data = data1 + data2
        filtered_data = [item for item in merged_data if item["sample_order"] <= 290]
        with open(first_file, "w") as f_out:
            json.dump(filtered_data, f_out, indent=4)