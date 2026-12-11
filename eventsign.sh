#!/usr/bin/env bash
# EventSign enrollment / verification from reconstructed air-writing trajectories.
#
#   ./eventsign.sh enroll --user alice --password F8J2W7 t1.csv t2.csv t3.csv
#   ./eventsign.sh verify --user alice [--brief|--json] query.csv [query2.csv ...]
#
# Trajectories: .csv with header x,y,t (any units), .npy (N,3) or .npz (key `trajectory`).
# They go straight into the password and behavior models; no front-end processing.
# Global option before the mode:  --profiles DIR  (default: ./profiles)
# Environment: PYTHON (interpreter), CUDA_VISIBLE_DEVICES (GPU choice; CPU works too).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PY=/scr/zhouyu/EVK4/event_sign_sandbox/ec_tracking_campaign/.venv/bin/python
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$DEFAULT_PY" ]]; then PYTHON="$DEFAULT_PY"; else PYTHON=python3; fi
fi
usage() { sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
mode=""
for a in "$@"; do case "$a" in enroll|verify) mode="$a"; break;; esac; done
if [[ -z "$mode" ]]; then usage; exit 2; fi
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON" -m eventsign.cli "$@"
