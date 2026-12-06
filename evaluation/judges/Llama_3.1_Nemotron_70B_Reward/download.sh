#!/usr/bin/env sh
set -eu
exec python -m evaluation.judges.download nvidia_reward "$@"
