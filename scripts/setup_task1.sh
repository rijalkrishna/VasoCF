#!/usr/bin/env bash
# Run from a networked Mac terminal. Only --live executes SELECT jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077

case "${1:---dry-run}" in
    --dry-run) mode=--dry-run ;;
    --release-only) mode=--release-only ;;
    --live) mode= ;;
    *) echo "Usage: bash scripts/setup_task1.sh [--dry-run|--live|--release-only]" >&2; exit 2 ;;
esac

if [[ ! -x venv/bin/python ]]; then
    if command -v python3.11 >/dev/null; then
        python3.11 -m venv venv
    else
        python3.10 -m venv venv
    fi
fi
if [[ ! -e config.yaml ]]; then
    cp -n config_template.yaml config.yaml
fi
if [[ "$mode" != --release-only ]]; then
    venv/bin/python -m pip install -q -r requirements.txt
    venv/bin/python -m pip check
    venv/bin/python -m src.check_environment --config config.yaml
fi

# Use the same project selection as the client. Keep a prompted ID in this shell.
get_job_project() {
    venv/bin/python -c 'import sys
from src.utils import Config
try:
    sys.stdout.write(Config("config.yaml").billing_project())
except ValueError as error:
    sys.exit(str(error))'
}
if ! project=$(get_job_project 2>/dev/null); then
    read -r -p "Your Google Cloud project ID for BigQuery jobs: " GOOGLE_CLOUD_PROJECT
    export GOOGLE_CLOUD_PROJECT
    project=$(get_job_project)
fi

# Preserve existing credentials and avoid changing the active gcloud configuration.
adc_dir="${CLOUDSDK_CONFIG:-$HOME/.config/gcloud}"
if [[ -z "${GOOGLE_APPLICATION_CREDENTIALS:-}" && ! -f "$adc_dir/application_default_credentials.json" ]]; then
    if ! command -v gcloud >/dev/null; then
        if ! command -v brew >/dev/null; then
            echo "Install Google Cloud CLI and rerun this command." >&2
            exit 1
        fi
        brew install --cask gcloud-cli
    fi
    echo "Sign in with your PhysioNet-linked Google account in the browser."
    gcloud auth application-default login --project="$project"
fi

venv/bin/python -m src.check_database --config config.yaml ${mode:+"$mode"}
