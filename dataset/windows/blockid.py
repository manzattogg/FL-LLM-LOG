"""Sessões por Block ID (HDFS).

Cada linha do log cita um ou mais blocos `blk_<id>`; uma sessão é o conjunto de linhas que
citam um mesmo bloco, em ordem. As sessões têm tamanho variável. Os rótulos vêm do
`anomaly_label.csv`, não das próprias linhas do log.
"""
import os
import re
from collections import defaultdict

import pandas as pd
from tqdm import tqdm

from dataset.common.helper import fixedSize_window  # noqa: F401  (mantido por simetria)

WINDOW_COLUMNS = ['BlockId', 'Content', 'Label']

_BLOCK_RE = re.compile(r'(blk_-?\d+)')


def load_raw(structured_csv, cfg):
    df = pd.read_csv(structured_csv, engine='c', na_filter=False, memory_map=True,
                     dtype={'Date': object, 'Time': object}, **cfg.read_csv_kwargs)
    print(f'number of messages in {structured_csv} is {len(df)}')
    return df


def window(df, cfg, raw_dir=None):
    """Agrupa as linhas em sessões por bloco e anexa o rótulo do bloco."""
    data_dict_content = defaultdict(list)  # mantém a ordem de inserção
    for _, row in tqdm(df.iterrows(), total=len(df)):
        for blk_id in set(_BLOCK_RE.findall(row['Content'])):
            data_dict_content[blk_id].append(row['Content'])

    data_df = pd.DataFrame(list(data_dict_content.items()), columns=['BlockId', 'Content'])

    label_path = os.path.join(raw_dir, cfg.label_file)
    blk_df = pd.read_csv(label_path)
    blk_label_dict = {row['BlockId']: (1 if row['Label'] == 'Anomaly' else 0)
                      for _, row in tqdm(blk_df.iterrows(), total=len(blk_df))}

    data_df['Label'] = data_df['BlockId'].map(blk_label_dict)

    # Blocos fora do anomaly_label.csv ficariam com rótulo NaN e escapariam tanto do filtro de
    # treino (só normais) quanto da avaliação; por isso são descartados.
    unlabeled = int(data_df['Label'].isna().sum())
    if unlabeled:
        print(f'WARNING: dropping {unlabeled} sessions with no entry in {cfg.label_file}')
        data_df = data_df.dropna(subset=['Label']).reset_index(drop=True)
    data_df['Label'] = data_df['Label'].astype(int)

    return data_df[WINDOW_COLUMNS]
