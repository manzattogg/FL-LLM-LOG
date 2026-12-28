"""Tokeniza o treino para o ajuste do modelo de linguagem.

Só as janelas normais (`Label == 0`) entram no treino, então nenhuma anomalia chega aos
clientes. O filtro é feito aqui, e o `train.csv` continua com todas as janelas. O teste também
é salvo no DatasetDict, mas a avaliação do projeto lê direto o `test.csv`.
"""
import os

import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

DEFAULT_MODEL = 'HuggingFaceTB/SmolLM-135M'
MAX_LENGTH = 1024


def tokenize_train_split(data_dir, model_name=DEFAULT_MODEL, max_length=MAX_LENGTH,
                         output_dir=None, read_csv_kwargs=None):
    """Salva num DatasetDict o treino tokenizado (só normais) e o teste com rótulos."""
    output_dir = output_dir or os.path.join(data_dir, 'tokenized')
    read_csv_kwargs = read_csv_kwargs or {}

    train_data = pd.read_csv(os.path.join(data_dir, 'train.csv'), **read_csv_kwargs)
    n_total = len(train_data)
    train_data = train_data[train_data['Label'] == 0]
    print(f'normal-only training data: {len(train_data)}/{n_total} sessions kept')

    test_data = pd.read_csv(os.path.join(data_dir, 'test.csv'), **read_csv_kwargs)
    if not {'Content', 'Label'}.issubset(test_data.columns):
        raise ValueError(f'{data_dir}/test.csv must contain Content and Label columns')

    dataset = DatasetDict({
        'train': Dataset.from_dict({
            'text': train_data['Content'].astype(str).tolist(),
        }),
        'test': Dataset.from_dict({
            'text': test_data['Content'].astype(str).tolist(),
            'label': pd.to_numeric(test_data['Label'], errors='raise').astype(int).tolist(),
        }),
    })

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    # Janelas longas perdem o início, não o fim: no BGL/Thunderbird a anomalia costuma estar
    # no final. O padding também fica à esquerda, como na avaliação.
    tokenizer.truncation_side = 'left'
    tokenizer.padding_side = 'left'

    def preprocess_function(examples):
        examples['text'] = [text + tokenizer.eos_token for text in examples['text']]
        return tokenizer(examples['text'], padding='max_length',
                         truncation=True, max_length=max_length)

    tokenized_train = dataset['train'].map(preprocess_function, batched=True)

    # A loss ignora o padding (-100). Como pad_token == eos_token, o padding é achado pela
    # attention_mask, e o EOS do fim da janela continua sendo previsto.
    def build_labels(batch):
        return {'labels': [[tok if m == 1 else -100 for tok, m in zip(ids, mask)]
                           for ids, mask in zip(batch['input_ids'], batch['attention_mask'])]}

    tokenized_train = tokenized_train.map(build_labels, batched=True)
    tokenized = DatasetDict({
        'train': tokenized_train,
        'test': dataset['test'],
    })

    tokenized.save_to_disk(output_dir)
    print(f'tokenized dataset saved to {output_dir}')

    lengths = [int(sum(m)) for m in tokenized['train']['attention_mask'][:5000]]
    if lengths:
        lengths.sort()
        p50 = lengths[len(lengths) // 2]
        p95 = lengths[int(0.95 * len(lengths)) - 1]
        truncated = sum(1 for x in lengths if x >= max_length)
        print(f'token length p50={p50} p95={p95} max_length={max_length}; '
              f'{100 * truncated / len(lengths):.1f}% of the sample hits the cap')
    return output_dir
