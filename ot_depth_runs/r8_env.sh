# r8_env.sh -- sourced (from ot_depth_runs/) by the R8 sbatch files and by the
# login-node steps of review/r8/RUNBOOK.md. Never put a token in this file.
source "$HOME/venvs/otbli/bin/activate"
export HF_HOME=/scratch/georgaki/hf_cache
# the Hugging Face token stays in $HOME (written by the user's own login);
# huggingface_hub would otherwise look for it under $HF_HOME
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export R8_MODEL=meta-llama/Llama-3.2-1B
if [ -f review/r8/r8_manifest.json ]; then
    R8_REV=$(python3 -c "import json; print(json.load(open('review/r8/r8_manifest.json'))['revision'])")
    export R8_REV
fi
