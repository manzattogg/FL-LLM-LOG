"""Mascaramento de variáveis nas mensagens de log.

Troca os parâmetros (IPs, ids de bloco, caminhos, números) por `<*>` e mantém as palavras da
mensagem, para o modelo continuar vendo texto real:

    "Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106"
    -> "Receiving block <*> src: <*>"

Não há mineração de templates (Drain, EventId): a mensagem nunca vira um id de template.

Receitas:
  * `logllm`      (padrão): os 15 padrões do LogLLM, servem para HDFS, BGL e Thunderbird.
                  Fonte: https://github.com/guanwei49/LogLLM/blob/master/customDataset.py
  * `legacy_hdfs`: 4 regexes específicas do HDFS, de trabalhos anteriores (FedDALE).
"""
import re

# --- logllm ---------------------------------------------------------------

_PATTERNS = [
    r'True',
    r'true',
    r'False',
    r'false',
    r'\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion)\b',
    r'\b(Mon|Monday|Tue|Tuesday|Wed|Wednesday|Thu|Thursday|Fri|Friday|Sat|Saturday|Sun|Sunday)\b',
    r'\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(\d{1,2})\s+\b',
    r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d{1,5})?',
    r'([0-9A-Fa-f]{2}:){11}[0-9A-Fa-f]{2}',
    r'([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}',
    r'[a-zA-Z0-9]*[:\.]*([/\\]+[^/\\\s\[\]]+)+[/\\]*',
    r'\b[0-9a-fA-F]{8}\b',
    r'\b[0-9a-fA-F]{10}\b',
    r'(\w+[\w\.]*)@(\w+[\w\.]*)\-(\w+[\w\.]*)',
    r'(\w+[\w\.]*)@(\w+[\w\.]*)',
    r'[a-zA-Z\.\:\-\_]*\d[a-zA-Z0-9\.\:\-\_]*',
]

_COMBINED = re.compile('|'.join(_PATTERNS))
_DOTS = re.compile(r'[\.]{3,}')

# --- legacy_hdfs ----------------------------------------------------------

_LEGACY_HDFS = [
    re.compile(r"(?<=blk_)[-\d]+"),                                    # id do bloco
    re.compile(r'\d+\.\d+\.\d+\.\d+'),                                 # IP
    re.compile(r"(/[-\w]+)+"),                                         # caminho de arquivo
    re.compile(r'(?<=[^A-Za-z0-9])(\-?\+?\d+)(?=[^A-Za-z0-9])|[0-9]+$'),  # números
]


def normalize(text: str) -> str:
    """Receita do LogLLM: encurta sequências de pontos e mascara os parâmetros."""
    text = _DOTS.sub('.. ', text)
    return _COMBINED.sub('<*>', text)


def normalize_legacy_hdfs(text: str) -> str:
    """Receita antiga do HDFS, com 4 regexes."""
    for pattern in _LEGACY_HDFS:
        text = pattern.sub('<*>', text)
    return text


NORMALIZERS = {
    'logllm': normalize,
    'legacy_hdfs': normalize_legacy_hdfs,
    'none': None,
}


def get_normalizer(name: str):
    """Busca uma receita de mascaramento pelo nome. `none` desliga o mascaramento."""
    if name not in NORMALIZERS:
        raise ValueError(f"unknown normalize recipe {name!r}; choose from {sorted(NORMALIZERS)}")
    return NORMALIZERS[name]
