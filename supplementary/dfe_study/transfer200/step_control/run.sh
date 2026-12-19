set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -O3 -march=native -fPIC -shared control.cpp -o control.so
for stage in train valid test; do python study.py "$stage"; done
