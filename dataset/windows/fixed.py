"""Janelas de tamanho fixo, sem sobreposição (BGL, Thunderbird).

Os dois datasets trazem um rótulo por linha no primeiro campo: '-' é normal, qualquer
código de alerta é anômalo. As linhas são ordenadas por Timestamp e agrupadas em janelas de
`cfg.window_size` linhas; uma janela é anômala se qualquer linha dela for.
"""
import pandas as pd

from dataset.common.helper import fixedSize_window

WINDOW_COLUMNS = ['Content', 'Label', 'item_Label']


def load_raw(structured_csv, cfg):
    """Lê o CSV estruturado e reduz a linhas ['Content', 'Label'] ordenadas."""
    df = pd.read_csv(structured_csv, engine='c', na_filter=False, memory_map=True,
                     **cfg.read_csv_kwargs)
    print(f'number of messages in {structured_csv} is {len(df)}')

    df['Label'] = df['Label'].apply(lambda x: 0 if x == '-' else 1)
    df['Timestamp'] = pd.to_numeric(df['Timestamp'], errors='coerce')
    df = df.dropna(subset=['Timestamp']).reset_index(drop=True)
    df = df.sort_values('Timestamp').reset_index(drop=True)
    if cfg.partition:
        df = select_group(df, cfg)
        print(f'group {cfg.group}: {len(df)} lines kept')
    # fixedSize_window monta as colunas de saída a partir das de entrada, então o DataFrame
    # precisa ter exatamente ['Content', 'Label'], nessa ordem.
    return df[['Content', 'Label']]


def select_group(df, cfg):
    """Linhas do grupo cfg.group, a partir das linhas ordenadas por Timestamp.

    role: linhas cujo nó (campo User) começa com cfg.group, por exemplo 'an' em an123.
    time: o período cfg.group entre n períodos seguidos. Os cortes caem na borda das janelas,
          então cada período tem as mesmas janelas que teria com o log inteiro.
    """
    kind, group = cfg.partition[0], cfg.group
    if kind == 'role':
        prefix = df['User'].astype(str).str.extract(r'^([A-Za-z\-]+)', expand=False)
        return df[prefix == group].reset_index(drop=True)
    n = cfg.partition[1]
    n_windows = -(-len(df) // cfg.step_size)
    start, end = (group * n_windows // n) * cfg.step_size, ((group + 1) * n_windows // n) * cfg.step_size
    return df.iloc[start:end].reset_index(drop=True)


def window(df, cfg, raw_dir=None):
    return fixedSize_window(df, cfg.window_size, cfg.step_size)[WINDOW_COLUMNS]
