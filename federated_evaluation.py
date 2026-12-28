"""
Avaliação do método.

Para cada cluster e cada dataset dos seus clientes, usa o modelo final do cluster e a decisão do cluster
no conjunto de teste do dataset:
    - AUROC e AUROC parcial (FPR ≤ 5%) da nota combinada
    - precisão, recall, F1 e FPR com o limiar do cluster
    - F1 com 1% de anomalias (média de 200 subamostras)
"""

import argparse
import os
import sys

# escolhe a GPU antes de importar o torch
for i, a in enumerate(sys.argv):
    if a == "--cuda_device" and i + 1 < len(sys.argv):
        os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[i + 1]

import json
import warnings

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM

from utils import combined_score, eval_tokenizer, f1_1pct, f1_at, pauc, score_with_adapter

warnings.filterwarnings("ignore")


# configuração

parser = argparse.ArgumentParser(description="Avaliação da proposta (FedCluster)")
parser.add_argument("--sim_name", type=str, required=True, help="Nome da simulação treinada")
parser.add_argument("--model_name", type=str, default="HuggingFaceTB/SmolLM-135M", help="Modelo pré-treinado")
parser.add_argument("--n_per_class", type=int, default=1000, help="Janelas de teste por classe")
parser.add_argument("--cuda_device", type=str, default="0", help="GPU a usar")
args = parser.parse_args()

results_path = f"fl-results/{args.sim_name}"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_set(path):

    """Embaralha e pega n_per_class janelas de cada classe."""

    df = pd.read_csv(f"{path}/test.csv", usecols=["Content", "Label"]).sample(frac=1, random_state=0)
    df = pd.concat([df[df["Label"] == 1].head(args.n_per_class), df[df["Label"] == 0].head(args.n_per_class)])

    return df["Content"].astype(str).tolist(), df["Label"].values


# avaliação de cada cluster nos datasets dos seus clientes

info = json.load(open(f"{results_path}/round_0/client_info.json"))
decisions = json.load(open(f"{results_path}/decision.json"))
last_round = max(int(d.split("_")[1]) for d in os.listdir(f"{results_path}/clusters/c0"))
base = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.float16).to(device)
tokenizer = eval_tokenizer(args.model_name)

results, all_scores = [], []
for j, dec in decisions.items():

    model_path = f"{results_path}/clusters/c{j}/round_{last_round}/global_model"
    paths = dict.fromkeys(info[str(c)]["dataset_path"] for c in dec["clientes"])     # datasets dos clientes do cluster

    for path in paths:

        name = os.path.basename(path.rstrip("/"))
        texts, y = test_set(path)
        scores = score_with_adapter(base, tokenizer, model_path, texts)
        s = combined_score(scores, dec)
        pred = s >= dec["threshold"]
        precision, recall, f1, fpr = f1_at(y, pred)

        results.append({"cluster": int(j), "dataset": name, "auroc": roc_auc_score(y, s), "pauc5": pauc(y, s),
                        "threshold": dec["threshold"], "precisao": precision, "recall": recall, "f1": f1, "fpr": fpr,
                        "f1_1pct": f1_1pct(y, pred)})
        all_scores.append(scores.assign(combinada=s, label=y, cluster=int(j), dataset=name))
        print(f"cluster {j} | {name}: AUROC {results[-1]['auroc']:.3f} | pAUC {results[-1]['pauc5']:.3f} | "
              f"F1 {f1:.3f} | F1 com 1% de anomalias {results[-1]['f1_1pct']:.3f}")

pd.DataFrame(results).to_csv(f"{results_path}/evaluation.csv", index=False)
pd.concat(all_scores, ignore_index=True).to_csv(f"{results_path}/test_scores.csv", index=False)
print(f"\nresultados em {results_path}/evaluation.csv")
