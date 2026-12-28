#!/bin/bash
# Baixa o dataset de: https://github.com/logpai/loghub
# ATENÇÃO: o Thunderbird.log tem cerca de 32 GB descompactado. Confira o espaço livre antes de rodar.
# Uso: download_thunderbird.sh [target_dir]   (padrão ${HOME}/.dataset/thunderbird)
set -euo pipefail

dir="${1:-${HOME}/.dataset/thunderbird}"
mkdir -p "$dir"
cd "$dir"

if [ ! -e Thunderbird.tar.gz ]; then
  wget "https://zenodo.org/records/8196385/files/Thunderbird.tar.gz?download=1" -O Thunderbird.tar.gz
fi
tar -xvzf Thunderbird.tar.gz
