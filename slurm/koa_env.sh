# Environment for every Slurm job on Koa: uv on PATH, its caches and Python in scratch (home is
# small), and the repo checkout as the working folder. Jobs source it from the repo root:
#   source slurm/koa_env.sh
# Install uv into $CDC_SCRATCH/bin once (curl -LsSf https://astral.sh/uv/install.sh | sh with
# UV_INSTALL_DIR set), then run `uv sync --extra detect` in a job (login nodes are noexec).
export CDC_SCRATCH=${CDC_SCRATCH:-/mnt/lustre/koa/scratch/$USER}
export PATH="$CDC_SCRATCH/bin:$PATH"
export UV_CACHE_DIR="$CDC_SCRATCH/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$CDC_SCRATCH/.uv-python"
cd "${SLURM_SUBMIT_DIR:-$CDC_SCRATCH/ICS-691C-Final-Project}"
