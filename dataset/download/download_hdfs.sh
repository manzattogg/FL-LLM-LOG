#!/bin/bash
# Baixa o dataset de: https://github.com/logpai/loghub
# Uso: download_hdfs.sh [target_dir]   (padrão ${HOME}/.dataset/hdfs)
set -euo pipefail

dir="${1:-${HOME}/.dataset/hdfs}"
mkdir -p "$dir"
cd "$dir"

zipfile="HDFS_1.tar.gz?download=1"
if [ ! -e "$zipfile" ]; then
  wget "https://zenodo.org/record/3227177/files/${zipfile}" -O "$zipfile"
fi
tar -xvzf "$zipfile"
