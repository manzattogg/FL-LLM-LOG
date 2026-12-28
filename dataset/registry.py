"""Configuração de cada dataset.

`raw_dir` (log bruto e `*_structured.csv`) fica separado da pasta de saída para as variantes
`_iid` reaproveitarem o CSV estruturado da base: o log do BGL (743 MB) e o do Thunderbird
(32 GB) só são processados uma vez.

`iid` define como o dataset é dividido em treino/validação/teste:
  * True: embaralha as janelas e depois corta (o HDFS é sempre assim);
  * False: corta as linhas em ordem cronológica, então o teste tem mudança de distribuição
    em relação ao treino.
A divisão do treino entre os clientes é feita depois, em `utils.split_data`.

`partition` gera dados não-IID: thunderbird_role e thunderbird_time têm uma subpasta por grupo
de linhas (tipo de nó ou período), por exemplo thunderbird_role/an/. Cada subpasta é preparada
como o thunderbird_iid e serve de dataset para os clientes daquele grupo.
"""
import os
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    log_name: str
    log_format: str
    windowing: str                      # 'blockid' | 'fixed'
    iid: bool
    download_script: str
    raw_name: str = None                # dataset de onde vem o log bruto; padrão: `name`
    window_size: int = 20
    step_size: int = 20
    max_lines: int = None               # lê só as primeiras linhas do log
    label_file: str = None              # hdfs: anomaly_label.csv
    read_csv_kwargs: dict = field(default_factory=dict)
    partition: tuple = None             # uma subpasta por grupo: ('role', prefixos) | ('time', n)
    group: object = None                # grupo desta config (definido por groups())

    @property
    def source(self):
        """Dataset de onde esta variante lê o log bruto e o CSV estruturado."""
        return self.raw_name or self.name

    def raw_dir_for(self, root):
        return os.path.join(root, self.source)

    def out_dir_for(self, root):
        return os.path.join(root, self.name)

    def groups(self):
        """Uma config por subpasta de grupo (<name>/<grupo>), ou [self] se não houver partição."""
        if not self.partition:
            return [self]
        kind, arg = self.partition
        if kind == 'role':
            return [replace(self, name=f'{self.name}/{r}', group=r) for r in arg]
        return [replace(self, name=f'{self.name}/t{k}', group=k) for k in range(arg)]


_HDFS_FORMAT = '<Date> <Time> <Pid> <Level> <Component>: <Content>'
_BGL_FORMAT = ('<Label> <Timestamp> <Date> <Node> <Time> <NodeRepeat> '
               '<Type> <Component> <Level> <Content>')
_TB_FORMAT = ('<Label> <Timestamp> <Date> <User> <Month> <Day> <Time> '
              '<Location> <Component>: <Content>')

DATASETS = {
    'hdfs': DatasetConfig(
        name='hdfs',
        log_name='HDFS.log',
        log_format=_HDFS_FORMAT,
        windowing='blockid',
        iid=True,
        label_file='anomaly_label.csv',
        download_script='download_hdfs.sh',
    ),
    'bgl': DatasetConfig(
        name='bgl',
        log_name='BGL.log',
        log_format=_BGL_FORMAT,
        windowing='fixed',
        iid=False,
        download_script='download_bgl.sh',
    ),
    'bgl_iid': DatasetConfig(
        name='bgl_iid',
        raw_name='bgl',
        log_name='BGL.log',
        log_format=_BGL_FORMAT,
        windowing='fixed',
        iid=True,
        download_script='download_bgl.sh',
    ),
    'thunderbird': DatasetConfig(
        name='thunderbird',
        log_name='Thunderbird.log',
        log_format=_TB_FORMAT,
        windowing='fixed',
        iid=False,
        max_lines=20_000_000,
        read_csv_kwargs={'on_bad_lines': 'skip'},
        download_script='download_thunderbird.sh',
    ),
    'thunderbird_iid': DatasetConfig(
        name='thunderbird_iid',
        raw_name='thunderbird',
        log_name='Thunderbird.log',
        log_format=_TB_FORMAT,
        windowing='fixed',
        iid=True,
        max_lines=20_000_000,
        read_csv_kwargs={'on_bad_lines': 'skip'},
        download_script='download_thunderbird.sh',
    ),
}

# Partições não-IID do Thunderbird, uma subpasta por grupo:
#   thunderbird_role/<r> : nós de um tipo (prefixo do hostname: an, bn, cn, dn, en)
#   thunderbird_time/t<k>: k-ésimo de 5 períodos seguidos, com o mesmo número de janelas
for _name, _partition in (('thunderbird_role', ('role', ('an', 'bn', 'cn', 'dn', 'en'))),
                          ('thunderbird_time', ('time', 5))):
    DATASETS[_name] = DatasetConfig(
        name=_name,
        raw_name='thunderbird',
        log_name='Thunderbird.log',
        log_format=_TB_FORMAT,
        windowing='fixed',
        iid=True,
        max_lines=20_000_000,
        read_csv_kwargs={'on_bad_lines': 'skip'},
        download_script='download_thunderbird.sh',
        partition=_partition,
    )

ALL_DATASETS = list(DATASETS)

DEFAULT_ROOT = os.path.expanduser('~/.dataset_logs')


def get(name):
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {ALL_DATASETS}")
    return DATASETS[name]


def resolve(spec):
    """Transforma 'all' ou uma lista separada por vírgulas numa lista de DatasetConfig."""
    if spec == 'all':
        return [DATASETS[n] for n in ALL_DATASETS]
    return [get(n.strip()) for n in spec.split(',') if n.strip()]
