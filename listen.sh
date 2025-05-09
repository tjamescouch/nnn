#!/bin/bash

while [ 1 ]
do
  echo listening
  python -m nnn.run_receiver --port 6006 
done
