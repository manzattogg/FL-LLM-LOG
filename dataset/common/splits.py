"""Divisão em treino/validação/teste (80/10/10), com semente.

Dois regimes, escolhidos por `cfg.iid`:
  * i.i.d.:   divide tudo em janelas, embaralha e corta por posição;
  * temporal: corta as linhas em ordem cronológica e só depois divide cada parte em janelas,
              para nenhuma janela ficar entre duas divisões.

No projeto, `train` dá as janelas normais de treino e de calibração dos clientes, `val` dá as
anomalias rotuladas e `test` é usado na avaliação.
"""
import os

SPLIT_SEED = 42
RATIOS = (0.8, 0.1, 0.1)
SPLITTER = ' ;-; '

SPLIT_NAMES = ('train', 'val', 'test')


def _cut_three_way(df):
    """Corta um DataFrame em 80/10/10 pela posição."""
    n = len(df)
    a = int(RATIOS[0] * n)
    b = int((RATIOS[0] + RATIOS[1]) * n)
    return (df.iloc[:a].reset_index(drop=True),
            df.iloc[a:b].reset_index(drop=True),
            df.iloc[b:].reset_index(drop=True))


def make_splits(raw_df, cfg, window_fn):
    """Devolve (train, val, test) em janelas, com `Content` ainda como lista de linhas.

    `window_fn(df, cfg)` transforma as linhas brutas do log em janelas/sessões.
    """
    if cfg.iid:
        windows = window_fn(raw_df, cfg)
        windows = windows.sample(frac=1, random_state=SPLIT_SEED).reset_index(drop=True)
        return _cut_three_way(windows)

    train_raw, val_raw, test_raw = _cut_three_way(raw_df)
    return tuple(window_fn(part, cfg) for part in (train_raw, val_raw, test_raw))


def finalize(df):
    """Adiciona `session_length` e junta as linhas de cada janela numa só string."""
    df = df.copy()
    df['session_length'] = df['Content'].apply(len)
    df['Content'] = df['Content'].apply(lambda lines: SPLITTER.join(lines))
    return df


def describe(df):
    """Estatísticas gravadas no `<split>_info.txt`."""
    n_anom = int(df['Label'].sum())
    return (f"max session length: {df['session_length'].max()}; "
            f"mean session length: {df['session_length'].mean()}\n"
            f"number of anomalous sessions: {n_anom}; "
            f"number of normal sessions: {len(df) - n_anom}; "
            f"number of total sessions: {len(df)}\n")


def write_splits(splits, out_dir):
    """Grava os CSVs de train/val/test e um `<split>_info.txt` para cada um."""
    os.makedirs(out_dir, exist_ok=True)
    for name, df in zip(SPLIT_NAMES, splits):
        df.to_csv(os.path.join(out_dir, f'{name}.csv'), index=False)
        stats = describe(df)
        with open(os.path.join(out_dir, f'{name}_info.txt'), 'w') as fh:
            fh.write(stats)
        print(f'{name} split:\n{stats}')
