#!/usr/bin/env bash
# Chạy toàn bộ phép đo (cần worker CPU đang chạy: python run_cpu_worker.py --port 5555)
set -e
cd "$(dirname "$0")"
MAXNEW=${MAXNEW:-128}
python measure_orchest.py profile --passes 1 --max-new $MAXNEW --out data
ES=$(python -c "import pandas as p; print(p.read_csv('data/service_requests.csv').service_ms.mean()/1000)")
LAMS=$(python -c "print(' '.join(f'{r/$ES:.5f}' for r in (0.4,0.6,0.8)))")
echo "E[S]=$ES s -> lambdas: $LAMS"
python measure_orchest.py load --max-new $MAXNEW --n-requests ${NREQ:-40} --lambdas $LAMS --out data
