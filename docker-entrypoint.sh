#!/usr/bin/env bash
# Container entry point.
#   demo                     run ./demo.sh (output on stdout)
#   enroll ... | verify ...  run ./eventsign.sh (global option --profiles DIR goes first)
#   bash | sh | python ...   run that command
#   help                     this text and the eventsign.sh usage
set -euo pipefail
APP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-help}" in
  demo)                shift; exec "$APP/demo.sh" "$@" ;;
  bash|sh|python*)     exec "$@" ;;
  help|-h|--help)      sed -n '2,6p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; echo; "$APP/eventsign.sh" || true ;;
  *)                   exec "$APP/eventsign.sh" "$@" ;;
esac
