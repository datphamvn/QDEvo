#!/bin/bash

# Define your API key here
API_KEY="31wKA0xEV3EWWOxomXUCV9P04wQbtCg3"

# Define the methods you want to test
METHODS=("hybrid" "novelty")

# Loop 3 times for each method
for run in {1..3}
do
    for method in "${METHODS[@]}"
    do
        echo "Starting Run #$run for Method: $method..."
        
        # Run the python script
        # We redirect specific logs to a file to keep things clean
        python run_qdevo.py \
            --keys "$API_KEY" \
            --method "$method" \
            --run_id "$run" > "output_${method}_${run}.log" 2>&1
        
        echo "Finished Run #$run for Method: $method"
    done
done

echo "All experiments completed!"