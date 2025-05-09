#!/bin/sh

for q in 0.2 0.1 0.05 0.02; do
    python -m nnn.run_sender --host $HOST --mode sparse --keep-p 0.5 \
                             --sparse-q $q --csv logs/sparse_q${q}.csv
done
