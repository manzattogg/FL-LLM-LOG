# FedCluster com Flower: aprendizado federado com clusters para detectar anomalias em logs

Modelos de linguagem pequenos (SmolLM-135M) ajustados com LoRA, de forma federada, para detectar anomalias em janelas
de log. Os clientes podem vir de sistemas diferentes (por exemplo BGL, Thunderbird e HDFS), e um modelo único para
todos piora a detecção. A proposta descobre esses grupos sozinha e treina um modelo por grupo, sem que nenhum cliente
compartilhe os seus logs.

## Como funciona

1. **Round 0.** Cada cliente recebe as suas janelas normais de treino, janelas normais de calibração e 3 anomalias
   rotuladas. Todos começam do mesmo adaptador LoRA.
2. **Round 1: clusterização.** Todos treinam a partir do adaptador inicial. O servidor compara as atualizações das
   matrizes B do LoRA (similaridade de cosseno), agrupa os clientes (agrupamento hierárquico, k de 2 a 6 pela maior
   silhueta) e **só separa em clusters se a maior silhueta for ≥ 0,58**. Abaixo disso não há estrutura, e todos ficam
   num cluster só (equivale ao FedAvg).
3. **Rounds seguintes.** Cada cliente treina a partir do modelo do seu cluster, e o servidor faz a média (FedAvg)
   dentro de cada cluster. A taxa de aprendizado cai de 1e-3 a 1e-5 em forma de cosseno.
4. **Decisão de cada cluster.** Cada janela recebe 5 notas de anomalia, a partir da previsão do próximo token
   (erro top-1, perda média, média das 10 maiores perdas, perda da pior linha e erro da pior linha). As notas são
   combinadas por uma regressão logística ajustada de forma federada: padronização comum, um modelo por cliente com as
   suas anomalias rotuladas e média dos pesos. O limiar maximiza o F1 esperado com 1% de anomalias, medido nas normais
   de calibração e nas anomalias rotuladas.

### O que muda com o Flower

O método é o mesmo de `proposta_final/`. Só a comunicação entre servidor e clientes no treino passa a usar o
[Flower](https://flower.ai) (simulação com Ray). A decisão de cada cluster e a avaliação continuam fora do Flower.

| Arquivo | Papel |
|---|---|
| `client.py` | cliente do Flower (`LLMClient`, um `NumPyClient`): recebe na criação a configuração fixa (pasta, modelo, passos, batch, semente) e, a cada round, os pesos do seu cluster, o número do round e a taxa de aprendizado; treina com os seus dados (`train_client`) e devolve os pesos treinados e as métricas do round (perda, tempo de treino, pico de memória da GPU). `get_client_app` monta o `ClientApp` |
| `server.py` | servidor do Flower: estratégia `FedCluster` (derivada da `FedAvg`), que envia a cada cliente o modelo do seu cluster, agrupa os clientes no round 1 e faz a média dentro de cada cluster; `get_server_app` monta o `ServerApp` e a configuração de cada round enviada aos clientes (número do round e taxa de aprendizado). As métricas dos clientes vão para `client_metrics.csv` |
| `federated_training.py` | round 0 (clientes e adapter inicial), simulação do Flower (`run_simulation`) e decisão de cada cluster |
| `federated_evaluation.py` | avaliação de cada cluster no teste dos datasets dos seus clientes |
| `utils.py` | funções gerais: divisão dos dados, treino local e pesos do LoRA (`get_parameters`/`set_parameters`), servidor (clusterização e gravação do modelo de cada cluster; a média dentro de cada cluster usa o `aggregate` da FedAvg do Flower), notas de anomalia, decisão federada e métricas |

Os pesos trafegam como uma lista de arrays numpy, na ordem alfabética dos nomes das matrizes do LoRA. As saídas em
`fl-results/<sim_name>/` são as mesmas da versão sem Flower, menos os adaptadores de cada cliente por round
(`round_<r>/client_<c>/`): os pesos treinados vão direto do cliente para o servidor, sem passar pelo disco.

## Como rodar

### Ambiente

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Dados

Os scripts esperam cada dataset já preparado numa pasta com:

- `tokenized/`: `DatasetDict` do Hugging Face com o split `train` (só janelas normais, já tokenizadas, coluna `text`);
- `val.csv` e `test.csv`: colunas `Content` (janela de log, linhas separadas por ` ;-; `) e `Label` (0 normal, 1 anomalia).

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
