# Environment setup

## Clone and prepare the checkout

```bash
git clone --recursive https://github.com/moonlightplague/ExcavatorVLA_new.git
cd ExcavatorVLA_new
conda create -n ExcavatorVLA-current python=3.12
conda activate ExcavatorVLA-current
bash scripts/setup/prepare.sh
```

The default targets install Isaac Sim and SmolVLA. You can select any
combination of `isaac`, `smolvla`, `act`, and `pi05` as script arguments.
For example, `bash scripts/setup/prepare.sh act` is enough for offline ACT setup.

The script creates the checkout's `isaacsim` and `models` links as needed. The
default shared directory is `/root/gpufree-data`. Set `EXCAVATOR_SHARED_DIR` to an
absolute, writable path to use another location on a fresh checkout.
Existing checkout links or directories are reused. Set up `data` on your
dataset storage before collecting episodes or training.

## ACT

Run this command with your Python 3.12 policy environment active.

```bash
bash scripts/setup/prepare.sh act
```

This installs `ExcavatorVLA-vlm/requirements.txt` into the active environment
and caches the ImageNet ResNet-18 weights in `models/torch-cache/hub/checkpoints`.
ACT learns its action head from excavator demonstrations. See the
[ACT training and evaluation guide](../ExcavatorVLA-vlm/README.md).

## π0.5

For a fresh tokenizer download, accept the usage terms with your Hugging Face
account, then authenticate in the active environment. The ACT and SmolVLA
targets install the `hf` CLI. [PaliGemma tokenizer repository](https://huggingface.co/google/paligemma-3b-pt-224)

```bash
hf auth login
bash scripts/setup/prepare.sh pi05
```

If you are setting up only π0.5 in a fresh environment, install the CLI first
with `python -m pip install 'huggingface-hub[cli]>=0.34.2,<0.36'`.
You can skip login when `models/pi05_tokenizer` already contains the tokenizer.

The script installs `ExcavatorVLA-vlm/requirements-pi05.txt` in
`.venv-pi05`, which inherits packages from the Python environment that created
it. Keep that environment available. The script downloads the pinned 14.5 GB
LeRobot checkpoint to `models/pi05_base` and fetches only tokenizer-related
files into `models/pi05_tokenizer`. It then checks the installed Transformers
implementation, the base-weight checksum, and offline tokenizer loading.
See the [π0.5 training and evaluation guide](../ExcavatorVLA-vlm/docs/pi05.md).

## Set paths for the workflow guides

Run these commands from the repository root in each new shell.

```bash
export BASE="$PWD"
export ISAAC_REPO="$BASE/ExcavatorVLA-isaac"
export POLICY_REPO="$BASE/ExcavatorVLA-smolvla"
export ISAAC_PYTHON="$BASE/run_isaac_python.sh"
export POLICY_PYTHON="$(command -v python)"
export PI05_PYTHON="$BASE/.venv-pi05/bin/python"
export DATA_ROOT="$BASE/data"
```

Use `ISAAC_PYTHON` for simulator commands. The wrapper gives Isaac Sim's bundled
`libpython` priority over system and Conda libraries. Starting Isaac with a
system library first in `LD_LIBRARY_PATH` can segfault during Python
initialization. ACT and SmolVLA commands use `POLICY_PYTHON`. Use `PI05_PYTHON`
for π0.5 commands.

See [collection and export](collection.md) for graphics runtime dependencies and [SmolVLA training](training.md) for the policy environment.
