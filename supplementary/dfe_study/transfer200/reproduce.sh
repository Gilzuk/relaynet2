#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
build(){
 python experiments_pack.py --restore
 for name in stress adapt mobile urban teacher coded acquisition; do
  out=$name
  if [[ $name = acquisition ]]; then out=acq; fi
  g++ -O3 -ffast-math -march=native -fPIC -shared "$name.cpp" -o "lib$out.so"
 done
 python implementation.py
 g++ -O3 -std=c++17 -march=native -ffast-math -shared -fPIC implementation.cpp -o impl2.so
}
report(){
 python factory_stats.py
 python field_report.py
 python robot_route.py
 python check_factory.py
}
case "${1:-report}" in
 report) report ;;
 build) build ;;
 import) python ca02_read.py "${2:?Pass the path to the original CA02 file}" ;;
 factory) build; python factory_link.py; python compact_factory.py; report ;;
 route) build; python ca02_replay.py; python ca02_short.py; report ;;
 timing) build; python field_timing.py; report ;;
 all) build; python factory_link.py; python compact_factory.py; python ca02_replay.py; python ca02_short.py; report ;;
 *) echo 'Choose report, import FILE, build, factory, route, timing or all' >&2; exit 2 ;;
esac
