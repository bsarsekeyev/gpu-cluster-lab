#!/usr/bin/env bash
# One image, two roles. `entrypoint.sh controller` runs slurmctld; `entrypoint.sh worker`
# runs slurmd. Both need munged up first — without it every Slurm RPC fails authentication,
# which surfaces as the confusing "Zero Bytes were transmitted or received" error.
set -euo pipefail

ROLE="${1:-worker}"

mkdir -p /run/munge && chown munge:munge /run/munge
# munged must run as the munge user; --force clears a stale socket left by an unclean stop.
runuser -u munge -- munged --force

# munged forks, so wait for its socket before starting Slurm — otherwise the first RPC
# fails authentication and surfaces as a misleading "Zero Bytes were transmitted" error.
# The `|| true` matters: under `set -e`, a failing test on the final iteration would
# otherwise kill the container before Slurm ever starts.
for _ in $(seq 1 50); do
  if [ -S /run/munge/munge.socket.2 ]; then break; fi
  sleep 0.1
done || true
if [ ! -S /run/munge/munge.socket.2 ]; then
  echo "[entrypoint] munged failed to start — Slurm cannot authenticate" >&2
  exit 69
fi

case "$ROLE" in
  controller)
    echo "[entrypoint] starting slurmctld"
    # -D keeps it in the foreground so Docker owns the process lifecycle.
    exec slurmctld -D -vvv
    ;;
  worker)
    echo "[entrypoint] starting slurmd as $(hostname)"
    exec slurmd -D -vvv
    ;;
  *)
    echo "[entrypoint] unknown role '$ROLE' (expected: controller | worker)" >&2
    exit 64
    ;;
esac
