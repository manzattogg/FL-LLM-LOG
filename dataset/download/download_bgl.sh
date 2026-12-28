#!/bin/bash
# Baixa o dataset de: https://github.com/logpai/loghub
# Uso: download_bgl.sh [target_dir]   (padrão ${HOME}/.dataset/bgl)
set -euo pipefail

dir="${1:-${HOME}/.dataset/bgl}"
mkdir -p "$dir"
cd "$dir"

if [ ! -e BGL.zip ]; then
  wget -O BGL.zip "https://zenodo.org/records/8196385/files/BGL.zip?download=1"
fi
unzip BGL.zip