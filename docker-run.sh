#!/usr/bin/env bash
# Run EventSign in Docker. Build the image once first (see Dockerfile):  docker build -t eventsign .
#
#   ./docker-run.sh demo
#   ./docker-run.sh enroll --user alice --password F8J2W7 a1.csv a2.csv a3.csv
#   ./docker-run.sh verify --user alice q.csv
#
# Input files: give paths inside the current directory (it is mounted read-only at /work).
# Profiles: ./profiles in this folder, the same directory eventsign.sh uses; kept between runs.
# Environment: IMAGE (default eventsign), GPUS (e.g. GPUS=all; needs the GPU image and the
# NVIDIA Container Toolkit), EVENTSIGN_PROFILES (another profile directory on the host).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-eventsign}"
args=(run --rm -i)
[[ -n "${GPUS:-}" ]] && args+=(--gpus "$GPUS")
[[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] && args+=(-e "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
case "${1:-help}" in
  demo|help|-h|--help) exec docker "${args[@]}" "$IMAGE" "$@" ;;
esac
profiles="${EVENTSIGN_PROFILES:-$HERE/profiles}"
mkdir -p "$profiles"
exec docker "${args[@]}" --user "$(id -u):$(id -g)" \
  -v "$(pwd -P)":/work:ro -w /work \
  -v "$(cd "$profiles" && pwd -P)":/app/profiles \
  "$IMAGE" "$@"
