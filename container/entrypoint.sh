#!/bin/bash
# scream: the image's entry point. It runs the repository's own scripts with what a container needs: the Strata checkout and
# Python environments built into the image, and servers that listen on all of the container's addresses (podman's -p decides who
# reaches them). Later options win, so --host / --port after the command replace the defaults here. docs/CONTAINER.md
set -euo pipefail
R=/opt/scream-p100
STRATA=/opt/strata
PYTHON=$STRATA/.venv/bin/python
die() { echo "scream: $*" >&2; exit 1; }

usage() {
  cat <<'EOF'
Scream P100: engines for two Tesla P100 16 GB. DATA is a folder under a mounted volume, e.g. /data/qwen4-35b.

  Qwen4-35B-A3B, Qwen3.8-Flash-Next 125B, Edge0-145B (q4e, strata-split-2)
    setup DATA [setup.sh options]       download and prepare a model (--model qwen4_35b|iq3_s|q4_k_xl|edge0)
    run DATA [run.sh options]           serve it (--config DATA/profile-one.json: one chat at a time)
  Inkling 2 Mini (ink2)
    ink2-setup DATA [--no-pictures]
    ink2-run DATA [CTX|256k|512k]
  Muse Glimmer 1.5 (mg), Mistral 5 Nano (m5n): get the files with 'hf download'
    mg --model FILE.gguf [--drafter FILE.gguf] [-c 262144]
    m5n --model FILE.gguf [--mmproj FILE.gguf] [-c 128k|256k|512k]

  Anything else runs as a command: hf, nvidia-smi, bash, ...
The API is on port 8080 (/health, /v1/chat/completions).
EOF
}

data_dir() {   # the command's DATA argument
  [ $# -ge 1 ] && [ "${1#-}" = "$1" ] || die "which folder? e.g. /data/mymodel ('help' lists the commands)"
}

ink2_venv() {   # ink2's scripts want DATA/venv: the image's environment has all it needs, so nothing is installed at run time
  mkdir -p "$1"
  [ -x "$1/venv/bin/python" ] && return
  if [ -L "$1/venv" ]; then rm "$1/venv"; fi
  [ ! -e "$1/venv" ] || die "$1/venv does not work in this container (made outside it?); move it away and try again"
  ln -s "$STRATA/.venv" "$1/venv"
}

cmd=${1:-help}
[ $# -eq 0 ] || shift
case "$cmd" in
  help|-h|--help) usage ;;
  setup) data_dir "$@"; d=$1; shift
         exec bash "$R/setup.sh" "$d" --strata "$STRATA" "$@" ;;
  run)   data_dir "$@"; d=$1; shift
         exec bash "$R/run.sh" "$d" --strata "$STRATA" --host 0.0.0.0 "$@" ;;
  ink2-setup) data_dir "$@"; ink2_venv "$1"
         exec bash "$R/engine-inkling2/setup.sh" "$@" ;;
  ink2-run) data_dir "$@"; ink2_venv "$1"
         export INK2_HOST=${INK2_HOST:-0.0.0.0}
         exec bash "$R/engine-inkling2/run.sh" "$@" ;;
  mg|m5n) export PY=$PYTHON PYTHONPATH=/opt/llama.cpp/gguf-py
         exec bash "$R/engine-$cmd/serve/run_server.sh" --host 0.0.0.0 --port 8080 "$@" ;;
  *) exec "$cmd" "$@" ;;
esac
