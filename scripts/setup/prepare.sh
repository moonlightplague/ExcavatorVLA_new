#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/setup/prepare.sh [isaac] [smolvla] [act] [pi05]
The default targets are isaac and smolvla. Run with your policy environment active.
Shared assets default to /root/gpufree-data (override with EXCAVATOR_SHARED_DIR).
EOF
}

if (( $# == 0 )); then
    set -- isaac smolvla
fi

install_isaac=false
install_smolvla=false
install_act=false
install_pi05=false
for target in "$@"; do
    case "$target" in
        isaac) install_isaac=true ;;
        smolvla) install_smolvla=true ;;
        act) install_act=true ;;
        pi05) install_pi05=true ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; echo "Unknown setup target: $target" >&2; exit 2 ;;
    esac
done

cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
repo_root="$PWD"
shared_dir="$(realpath -m -- "${EXCAVATOR_SHARED_DIR:-/root/gpufree-data}")"
model_dir="$repo_root/models"
vlm_repo="$repo_root/ExcavatorVLA-vlm"

if { $install_act || $install_pi05; } && [[ ! -f "$vlm_repo/requirements.txt" ]]; then
    echo "Initialize the policy submodule with git submodule update --init --recursive." >&2
    exit 1
fi

link_shared_dir() {
    local name="$1"
    if [[ ! -e "$name" && ! -L "$name" ]]; then
        ln -sT -- "$shared_dir/$name" "$name"
    fi
}

prepare_isaac() (
    local isaac_dir staging archive
    isaac_dir="$(realpath -m -- "$repo_root/isaacsim")"
    if [[ -x "$isaac_dir/python.sh" && -d "$isaac_dir/kit/python/lib" ]]; then
        return
    fi
    if [[ -e "$isaac_dir" ]]; then
        echo "Isaac Sim installation is incomplete at $isaac_dir." >&2
        exit 1
    fi
    mkdir -p -- "$(dirname -- "$isaac_dir")"
    staging="$(mktemp -d "$(dirname -- "$isaac_dir")/.isaacsim.XXXXXX")"
    trap 'rm -rf -- "$staging"' EXIT
    archive=isaac-sim-standalone-6.1.0-linux-x86_64.zip
    wget -O "$staging/$archive" "https://downloads.isaacsim.nvidia.com/$archive"
    unzip -q "$staging/$archive" -d "$staging/install"
    mv -T -- "$staging/install" "$isaac_dir"
    (cd "$isaac_dir" && ./post_install.sh)
)

download_checkpoint() {
    local interpreter="$1"
    shift
    HF_HUB_OFFLINE=0 "$interpreter" - "$@" <<'PY'
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

repo_id, revision, directory, *files = sys.argv[1:]
directory = Path(directory)

def needs_download(name):
    path = directory / name
    # A Git LFS pointer is a small text file, even when the filename is correct.
    minimum_size = 1024 * 1024 if name == 'model.safetensors' else 1
    return not path.is_file() or path.stat().st_size < minimum_size

missing = [name for name in files if needs_download(name)]
if missing:
    snapshot_download(repo_id, revision=revision, local_dir=directory, allow_patterns=missing)
    if any(needs_download(name) for name in missing):
        raise SystemExit(f'Incomplete {repo_id} checkpoint at {directory}')
PY
}

if $install_isaac; then
    link_shared_dir isaacsim
    prepare_isaac
fi

if $install_smolvla || $install_act || $install_pi05; then
    link_shared_dir models
    mkdir -p -- "$(realpath -m -- "$model_dir")"
fi

requirements=()
if $install_smolvla; then
    requirements+=(-r requirements.txt)
fi
if $install_act; then
    requirements+=(-r "$vlm_repo/requirements.txt")
fi
if (( ${#requirements[@]} )); then
    python -m pip install "${requirements[@]}"
fi

if $install_smolvla; then
    download_checkpoint python lerobot/smolvla_base main "$model_dir/smolvla_base" \
        config.json model.safetensors policy_preprocessor.json policy_postprocessor.json \
        policy_preprocessor_step_5_normalizer_processor.safetensors \
        policy_postprocessor_step_0_unnormalizer_processor.safetensors
fi

if $install_act; then
    TORCH_HOME="$model_dir/torch-cache" python - <<'PY'
from torchvision.models import ResNet18_Weights

ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True, map_location="cpu")
PY
fi

if $install_pi05; then
    pi05_python="$repo_root/.venv-pi05/bin/python"
    if [[ ! -x "$pi05_python" ]]; then
        python -m venv --system-site-packages "$repo_root/.venv-pi05"
    fi
    "$pi05_python" -m pip install -r "$vlm_repo/requirements-pi05.txt"
    download_checkpoint "$pi05_python" lerobot/pi05_base 22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0 \
        "$model_dir/pi05_base" config.json model.safetensors policy_preprocessor.json policy_postprocessor.json

    tokenizer_dir="$model_dir/pi05_tokenizer"
    tokenizer_args=()
    if [[ ! -s "$tokenizer_dir/tokenizer_config.json" || \
        ( ! -s "$tokenizer_dir/tokenizer.json" && ! -s "$tokenizer_dir/tokenizer.model" ) ]]; then
        echo "Fetching the PaliGemma tokenizer. Accept access to google/paligemma-3b-pt-224 and run hf auth login if prompted."
        tokenizer_args+=(--fetch-tokenizer)
    fi
    "$pi05_python" "$vlm_repo/scripts/prepare_pi05.py" "${tokenizer_args[@]}"
fi
