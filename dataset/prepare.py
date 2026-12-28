"""Prepara os datasets do início ao fim, com um comando.

    python -m dataset.prepare --datasets bgl_iid,thunderbird_iid,hdfs
    python -m dataset.prepare --datasets bgl,bgl_iid --from_stage window
    python -m dataset.prepare --datasets thunderbird_role,thunderbird_time

Cinco etapas, cada uma pulada quando a sua saída já existe:

    download  -> {raw_dir}/{log_name}
    structure -> {raw_dir}/{log_name}_structured.csv   (as variantes _iid usam o da base)
    window    -> {out_dir}/{train,val,test}.csv        80/10/10, com semente
    normalize -> mascara os CSVs no lugar e grava o marcador {out_dir}/.normalized
    tokenize  -> {out_dir}/tokenized/                  só janelas normais

As variantes particionadas (thunderbird_role, thunderbird_time) geram uma subpasta por grupo
({out_dir}/<grupo>/), cada uma com os mesmos arquivos de um dataset comum.
"""
import argparse
import functools
import json
import os
import subprocess
import sys

import pandas as pd

from dataset import registry
from dataset.common import splits as splits_mod
from dataset.common.helper import structure_log
from dataset.common.normalize import get_normalizer
from dataset.common.tokenize import DEFAULT_MODEL, MAX_LENGTH, tokenize_train_split
from dataset.windows import blockid, fixed

STAGES = ['download', 'structure', 'window', 'normalize', 'tokenize']

WINDOWERS = {'blockid': blockid, 'fixed': fixed}

DOWNLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'download')
STAMP = '.normalized'


def _raw_root(root, args):
    """Pasta de onde são lidos os logs brutos e os CSVs estruturados (pode ser diferente da raiz de saída)."""
    return os.path.expanduser(args.raw_root) if args.raw_root else root


def _structured_path(cfg, raw_root):
    return os.path.join(cfg.raw_dir_for(raw_root), cfg.log_name + '_structured.csv')


# --- etapas ---------------------------------------------------------------

def stage_download(cfg, root, args):
    raw_root = _raw_root(root, args)
    raw_dir = cfg.raw_dir_for(raw_root)
    log_path = os.path.join(raw_dir, cfg.log_name)
    if os.path.exists(log_path):
        print(f'[{cfg.name}] download: {log_path} exists, skipping')
        return
    if os.path.exists(_structured_path(cfg, raw_root)):
        print(f'[{cfg.name}] download: structured CSV exists, raw log not needed, skipping')
        return
    script = os.path.join(DOWNLOAD_DIR, cfg.download_script)
    print(f'[{cfg.name}] download: running {script}')
    subprocess.run(['bash', script, raw_dir], check=True)


def stage_structure(cfg, root, args):
    raw_root = _raw_root(root, args)
    path = _structured_path(cfg, raw_root)
    if os.path.exists(path):
        print(f'[{cfg.name}] structure: {path} exists, skipping')
        return
    raw_dir = cfg.raw_dir_for(raw_root)
    print(f'[{cfg.name}] structure: field-splitting {cfg.log_name} (no template mining)')
    structure_log(raw_dir, raw_dir, cfg.log_name, cfg.log_format,
                  start_line=0, end_line=cfg.max_lines)


def stage_window(cfg, root, args):
    out_dir = cfg.out_dir_for(root)
    paths = {n: os.path.join(out_dir, f'{n}.csv') for n in splits_mod.SPLIT_NAMES}
    existing = [p for p in paths.values() if os.path.exists(p)]

    if len(existing) == len(paths) and not args.force:
        print(f'[{cfg.name}] window: train/val/test all exist, skipping')
        return
    if existing and not args.force:
        print(f'[{cfg.name}] window: REFUSING to overwrite existing splits without --force.')
        print('  These files would be replaced:')
        for p in existing:
            print(f'    {p}')
        print('  Re-run with --force, or send output elsewhere with --dataset_root.')
        raise SystemExit(1)

    raw_root = _raw_root(root, args)
    mod = WINDOWERS[cfg.windowing]
    raw = mod.load_raw(_structured_path(cfg, raw_root), cfg)

    regime = 'i.i.d. (window, shuffle, then cut)' if cfg.iid else \
             'temporal (cut raw lines, then window each part)'
    print(f'[{cfg.name}] window: 80/10/10 {regime}, seed={splits_mod.SPLIT_SEED}')

    window_fn = functools.partial(mod.window, raw_dir=cfg.raw_dir_for(raw_root))
    parts = splits_mod.make_splits(raw, cfg, window_fn)
    parts = tuple(splits_mod.finalize(p) for p in parts)
    splits_mod.write_splits(parts, out_dir)

    # Janelas novas ainda não estão mascaradas: apaga o marcador para `normalize` rodar de novo.
    stamp = os.path.join(out_dir, STAMP)
    if os.path.exists(stamp):
        os.remove(stamp)


def stage_normalize(cfg, root, args):
    out_dir = cfg.out_dir_for(root)
    stamp = os.path.join(out_dir, STAMP)

    if os.path.exists(stamp) and not args.force:
        with open(stamp) as fh:
            print(f'[{cfg.name}] normalize: already applied ({fh.read().strip()}), skipping')
        return

    fn = get_normalizer(args.normalize)
    if fn is None:
        print(f'[{cfg.name}] normalize: recipe "none", leaving text unmasked')
    else:
        for name in splits_mod.SPLIT_NAMES:
            path = os.path.join(out_dir, f'{name}.csv')
            data = pd.read_csv(path, **cfg.read_csv_kwargs)
            data['Content'] = data['Content'].astype(str).apply(fn)
            # Grava num arquivo temporário antes, para não corromper o CSV se o processo parar no meio.
            tmp = path + '.tmp'
            data.to_csv(tmp, index=False)
            os.replace(tmp, path)
            print(f'[{cfg.name}] normalize: masked {name}.csv ({len(data)} rows)')

    with open(stamp, 'w') as fh:
        json.dump({'recipe': args.normalize}, fh)


def stage_tokenize(cfg, root, args):
    out_dir = cfg.out_dir_for(root)
    tokenized = os.path.join(out_dir, 'tokenized')
    if os.path.exists(os.path.join(tokenized, 'dataset_dict.json')) and not args.force:
        print(f'[{cfg.name}] tokenize: {tokenized} exists, skipping')
        return
    tokenize_train_split(out_dir, model_name=args.tokenizer, max_length=args.max_length,
                         read_csv_kwargs=cfg.read_csv_kwargs)


STAGE_FNS = {
    'download': stage_download,
    'structure': stage_structure,
    'window': stage_window,
    'normalize': stage_normalize,
    'tokenize': stage_tokenize,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--datasets', type=str, default='all',
                        help=f"'all' or a comma-separated subset of {registry.ALL_DATASETS}")
    parser.add_argument('--dataset_root', type=str, default=registry.DEFAULT_ROOT,
                        help='Root the prepared splits are written to')
    parser.add_argument('--raw_root', type=str, default=None,
                        help='Root the raw logs and *_structured.csv are read from. '
                             'Defaults to --dataset_root. Point it at an existing copy of '
                             'the raw logs to avoid re-downloading 32 GB of Thunderbird.')
    parser.add_argument('--normalize', type=str, default='logllm',
                        choices=['logllm', 'legacy_hdfs', 'none'],
                        help='Variable-masking recipe. Masks parameters only; message '
                             'words are always preserved (no template mining)')
    parser.add_argument('--from_stage', type=str, default='download', choices=STAGES)
    parser.add_argument('--only_stage', type=str, default=None, choices=STAGES)
    parser.add_argument('--tokenizer', type=str, default=DEFAULT_MODEL)
    parser.add_argument('--max_length', type=int, default=MAX_LENGTH)
    parser.add_argument('--force', action='store_true',
                        help='Re-run stages even when their output exists, and allow '
                             'overwriting existing split CSVs')
    args = parser.parse_args()

    root = os.path.expanduser(args.dataset_root)
    configs = [g for cfg in registry.resolve(args.datasets) for g in cfg.groups()]

    if args.only_stage:
        stages = [args.only_stage]
    else:
        stages = STAGES[STAGES.index(args.from_stage):]

    print(f'root={root}')
    print(f'datasets={[c.name for c in configs]}')
    print(f'stages={stages}\n')

    for cfg in configs:
        print(f'===== {cfg.name} =====')
        os.makedirs(cfg.out_dir_for(root), exist_ok=True)
        for stage in stages:
            STAGE_FNS[stage](cfg, root, args)
        print()

    print('All datasets ready.')


if __name__ == '__main__':
    sys.exit(main())
