# Baseado no pré-processamento do LogLLM: https://github.com/guanwei49/LogLLM/tree/master
# Logs do LogHub: https://github.com/logpai/loghub
#
# Separa os campos do log bruto em `<log>_structured.csv` e monta janelas de tamanho fixo.
# Não há mineração de templates (Drain): o modelo vê as palavras reais de cada mensagem.

import os
import re
from datetime import datetime

import pandas as pd


def fixedSize_window(raw_data, window_size, step_size):
    """Janelas sem sobreposição, com número fixo de linhas, sobre `raw_data`.

    `raw_data` precisa ter exatamente as colunas ['Content', 'Label'], nessa ordem:
    o DataFrame devolvido é montado como list(raw_data.columns) + ['item_Label'].
    Uma janela é anômala se qualquer linha dela for (agregação por OU / máximo).
    """
    aggregated = [
        [raw_data['Content'].iloc[i:i + window_size].values,
         max(raw_data['Label'].iloc[i:i + window_size]),
         raw_data['Label'].iloc[i:i + window_size].values.tolist()
         ]
        for i in range(0, len(raw_data), step_size)
    ]
    return pd.DataFrame(aggregated, columns=list(raw_data.columns) + ['item_Label'])


def log_to_dataframe(log_file, regex, headers, start_line, end_line):
    """Transforma um arquivo de log bruto num DataFrame com os campos do seu formato."""
    log_messages = []
    linecount = 0
    cnt = 0

    if end_line is None:
        with open(log_file, 'r', encoding='latin-1') as fin:
            while True:
                line = fin.readline()
                if not line:
                    break
                cnt += 1
                try:
                    match = regex.search(line.strip())
                    message = [match.group(header) for header in headers]
                    log_messages.append(message)
                    linecount += 1
                except Exception:
                    pass
    else:
        line_pos = -1
        with open(log_file, 'r', encoding='latin-1') as fin:
            while True:
                line = fin.readline()
                line_pos += 1
                if line_pos < start_line:
                    continue
                if not line or line_pos >= end_line:
                    break
                cnt += 1
                try:
                    match = regex.search(line.strip())
                    message = [match.group(header) for header in headers]
                    log_messages.append(message)
                    linecount += 1
                except Exception:
                    pass

    print("Total size after encoding is", linecount, cnt)
    if cnt and linecount / cnt < 0.99:
        # Linhas fora do formato são descartadas; sem este aviso, um log_format errado
        # perderia a maior parte do dataset sem ninguém perceber.
        print(f"WARNING: only {linecount}/{cnt} lines matched the log format "
              f"({100 * linecount / cnt:.1f}%) -- check log_format")
    return pd.DataFrame(log_messages, columns=headers)


def generate_logformat_regex(logformat):
    """Monta uma regex com grupos nomeados que separa uma linha de log nos campos do formato."""
    headers = []
    splitters = re.split(r'(<[^<>]+>)', logformat)
    regex = ''
    for k in range(len(splitters)):
        if k % 2 == 0:
            splitter = re.sub(' +', '\\\s+', splitters[k])
            regex += splitter
        else:
            header = splitters[k].strip('<').strip('>')
            regex += '(?P<%s>.*?)' % header
            headers.append(header)
    regex = re.compile('^' + regex + '$')
    return headers, regex


def structure_log(input_dir, output_dir, log_name, log_format, start_line=0, end_line=None):
    print('Structuring file: ' + os.path.join(input_dir, log_name))
    start_time = datetime.now()
    headers, regex = generate_logformat_regex(log_format)
    df_log = log_to_dataframe(os.path.join(input_dir, log_name), regex, headers, start_line, end_line)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    df_log.to_csv(os.path.join(output_dir, log_name + '_structured.csv'), index=False, escapechar='\\')

    print('Structuring done. [Time taken: {!s}]'.format(datetime.now() - start_time))
