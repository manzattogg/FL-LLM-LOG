# Aprendizado federado de SLMs com clusters para detectar anomalias em logs

Modelos de linguagem pequenos (SLMs) ajustados com LoRA, de forma federada, para detectar anomalias em janelas
de log. Em logs, os clientes podem vir de sistemas diferentes (por exemplo BGL, Thunderbird e HDFS) ou até com divisões não-IID dentro do mesmo sistema, e um modelo único para todos piora a detecção. A proposta descobre esses grupos sozinha e treina um modelo por grupo, que possui também possui suas próprias técnicas de decisão e limiar personalizadas, sem que nenhum cliente compartilhe os seus logs.

## Como funciona

1. **Round 0.** Cada cliente recebe as suas janelas normais de treino, janelas normais de calibração e 3 anomalias
   rotuladas. Todos começam do mesmo adaptador LoRA.
2. **Round 1: clusterização.** Todos treinam a partir do adaptador inicial. O servidor compara as atualizações das
   matrizes B do LoRA (similaridade de cosseno), agrupa os clientes (agrupamento hierárquico, k de 2 a 6 pela maior
   silhueta) e faz a separação em clusters se for necessário.
3. **Rounds seguintes.** Cada cliente treina a partir do modelo do seu cluster, e o servidor faz a média (FedAvg)
   dentro de cada cluster. A taxa de aprendizado cai de 1e-3 a 1e-5 em forma de cosseno.
4. **Decisão de cada cluster.** Cada janela recebe 5 notas de anomalia, a partir da previsão do próximo token
   (erro top-1, perda média, média das 10 maiores perdas, perda da pior linha e erro da pior linha). As notas são
   combinadas por uma regressão logística ajustada de forma federada, padronização comum, um modelo por cliente com as
   suas anomalias rotuladas e média dos pesos. O limiar maximiza o F1 esperado com 1% de anomalias, medido nas normais
   de calibração e nas anomalias rotuladas.

## Como rodar

### Ambiente

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Dados

Rode a partir da raiz do projeto, com o ambiente ativado (o download usa `wget`, `tar` e `unzip`):

```bash
python -m dataset.prepare --datasets bgl_iid,thunderbird_iid,hdfs --dataset_root ../../.dataset_logs
```

Se o comando for interrompido, apague os arquivos incompletos em `<dataset_root>/` antes de rodar de novo.

#### Parâmetros principais

- `--datasets`: nomes separados por vírgula, ou `all` para todos (padrão `all`). Opções:
  - `hdfs`, `bgl_iid`, `thunderbird_iid`: divisão aleatória entre treino, validação e teste;
  - `bgl`, `thunderbird`: divisão em ordem cronológica;
  - `thunderbird_role`, `thunderbird_time`: não-IID, com uma subpasta por grupo (`an`, `bn`, `cn`, `dn`, `en` e `t0` a
    `t4`). No treinamento, passe cada subpasta separadamente, por exemplo `../../.dataset_logs/thunderbird_role/an`.
- `--dataset_root`: pasta onde os dados são salvos (padrão `~/.dataset_logs`).
- `--raw_root`: pasta com os logs brutos, se já estiverem baixados em outro lugar (padrão: a mesma de `--dataset_root`).
- `--tokenizer`: tokenizador do Hugging Face (padrão `HuggingFaceTB/SmolLM-135M`); use o mesmo modelo de `--model_name`
  no treinamento.
- `--from_stage window --force`: refaz os dados a partir dos logs já baixados, sobrescrevendo os anteriores.

### Treinamento federado

Os clientes são simulados pelo Flower em processos do Ray e treinam um de cada vez na GPU escolhida.

```bash
python federated_training.py --sim_name "entre_seed0" \
    --dataset_paths ../../.dataset_logs/bgl_iid ../../.dataset_logs/thunderbird_iid ../../.dataset_logs/hdfs \
    --clients_per_dataset 5 \
    --num_rounds 20 \
    --max_steps 25 \
    --batch_size 32 \
    --lora_rank 8 \
    --seed 0 \
    --cuda_device "0"
```

#### Parâmetros principais

- `--sim_name`: nome da simulação (os resultados ficam em `fl-results/<sim_name>/`).
- `--dataset_paths`: pastas dos datasets; cada uma vira `--clients_per_dataset` clientes.
- `--clients_per_dataset`: clientes por dataset.
- `--num_rounds`: rounds de treino federado.
- `--max_steps`: passos de treino de cada cliente por round.
- `--batch_size`: tamanho do batch no treino local.
- `--lora_rank`: rank do LoRA (alpha = 2 × rank).
- `--n_train`, `--n_cal`, `--n_labeled`: janelas normais de treino, de calibração e anomalias rotuladas por cliente
  (padrão 100, 100 e 3).
- `--sil_threshold`: silhueta mínima para separar em clusters (padrão 0,58).
- `--model_name`: modelo pré-treinado no Hugging Face.
- `--seed`: semente (dados dos clientes, adaptador inicial e treino).
- `--cuda_device`: GPU a usar.
- `--ray_tmp`: pasta temporária do Ray (padrão `/tmp/ray_<usuário>`, para não colidir com o Ray de outros usuários).

### Avaliação

```bash
python federated_evaluation.py --sim_name "entre_seed0" --cuda_device "0"
```

Para cada cluster e cada dataset dos seus clientes, usa o modelo final do cluster no teste do dataset (1000 janelas
anômalas e 1000 normais) e salva em `fl-results/<sim_name>/evaluation.csv`:

- `auroc` e `pauc5`: AUROC e AUROC parcial até 5% de falsos positivos da nota combinada;
- `precisao`, `recall`, `f1`, `fpr`: com o limiar do cluster, no recorte 50/50;
- `f1_1pct`: F1 médio em subamostras com 1% de anomalias.

As notas de cada janela ficam em `test_scores.csv`.

#### Parâmetros principais

- `--sim_name`: nome da simulação treinada.
- `--model_name`: modelo pré-treinado (o mesmo do treino).
- `--n_per_class`: janelas de teste por classe (padrão 1000).
- `--cuda_device`: GPU a usar.
