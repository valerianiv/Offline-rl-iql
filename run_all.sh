#!/bin/bash
set -e

python download_data.py --env hopper-medium-v2

for seed in 0 1 2; do
    python iql.py --env hopper-medium-v2 --seed $seed
done

python plot_results.py
python make_figures.py
