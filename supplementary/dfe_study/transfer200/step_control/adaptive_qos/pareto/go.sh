set -eu
export OPENBLAS_NUM_THREADS=1
g++ -O3 -march=native -shared -fPIC qos.cpp -o qos.so
python check.py
python run.py
