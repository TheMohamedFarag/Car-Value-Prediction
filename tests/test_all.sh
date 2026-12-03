#!/bin/sh
# Run the whole test suite (used by the Dockerfile, also works locally).
set -e
cd "$(dirname "$0")/.."
python -m pytest -q -p no:cacheprovider -W ignore tests
