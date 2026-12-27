#!/usr/bin/env bash
# One minute to prove every step works, then the real training.
#   gpu train 60 rain -- scripts/train_rain.sh
cd "$(dirname "$0")/.."
.venv-gpu/bin/python -m probably_rain.learn 1 && .venv-gpu/bin/python -m probably_rain.learn 30
