"""
Treino federado da proposta

    1. Round 0: cria os clientes e o adapter LoRA inicial.
    2. Rounds 1..N:
         - client.py: cada cliente recebe o modelo do seu cluster, treina com os seus dados e devolve os pesos e as
           métricas do round
         - server.py: no round 1 agrupa os clientes pela similaridade das atualizações das matrizes B do
           LoRA em todo round faz FedAvg dentro de cada cluster
    3. No fim, cada cluster ajusta a sua decisão (pesos das 5 notas + limiar) com as normais de treino e de calibração
       e as anomalias rotuladas dos seus clientes
"""

import argparse
import getpass
import os
import sys

# escolhe a GPU antes de importar o torch
for i, a in enumerate(sys.argv):
    if a == "--cuda_device" and i + 1 < len(sys.argv):
        os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[i + 1]

import json
import warnings

import torch
from flwr.simulation import run_simulation
from transformers import AutoModelForCausalLM

from client import get_client_app
from server import get_server_app
from utils import ADAPTER, client_scores, eval_tokenizer, fit_decision, initialize_model, split_data

warnings.filterwarnings("ignore")

# recebe os argumentos

parser = argparse.ArgumentParser(description="Treino federado da proposta (FedCluster) com o Flower")
parser.add_argument("--sim_name", type=str, required=True, help="Nome da simulação (pasta em fl-results/)")
parser.add_argument("--dataset_paths", type=str, nargs="+", required=True,
                    help="Pastas dos datasets preparados (cada uma com tokenized/, val.csv e test.csv)")
parser.add_argument("--clients_per_dataset", type=int, default=5, help="Clientes criados a partir de cada dataset")
parser.add_argument("--num_rounds", type=int, default=20, help="Rounds de treino federado")
parser.add_argument("--max_steps", type=int, default=25, help="Passos de treino de cada cliente por round")
parser.add_argument("--batch_size", type=int, default=32, help="Tamanho do batch no treino local")
parser.add_argument("--lora_rank", type=int, default=8, help="Rank do LoRA")
parser.add_argument("--n_train", type=int, default=100, help="Janelas normais de treino por cliente")
parser.add_argument("--n_cal", type=int, default=100, help="Janelas normais de calibração por cliente")
parser.add_argument("--n_labeled", type=int, default=3, help="Anomalias rotuladas por cliente")
parser.add_argument("--sil_threshold", type=float, default=0.58, help="Silhueta mínima para separar em clusters")
parser.add_argument("--kmax", type=int, default=6, help="Maior número de clusters testado")
parser.add_argument("--model_name", type=str, default="HuggingFaceTB/SmolLM-135M", help="Modelo pré-treinado")
parser.add_argument("--seed", type=int, default=42, help="Semente (dados dos clientes, LoRA inicial e treino)")
parser.add_argument("--cuda_device", type=str, default="0", help="GPU a usar")
parser.add_argument("--ray_tmp", type=str, default=f"/tmp/ray_{getpass.getuser()}",
                    help="Pasta temporária do Ray (uma por usuário, para não misturar com o Ray de outras pessoas)")
args = parser.parse_args()

results_path = os.path.abspath(f"fl-results/{args.sim_name}")   # caminho absoluto: os clientes rodam em outros processos
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# round 0: definição inicial - clientes e adapter (LoRA)

os.makedirs(f"{results_path}/round_0", exist_ok=True)
torch.manual_seed(args.seed)
initialize_model(args.model_name, args.lora_rank, f"{results_path}/round_0/global_model")
client_data = split_data(args.dataset_paths, args.clients_per_dataset, args.n_train, args.n_cal, args.n_labeled,
                         args.seed, f"{results_path}/round_0")

info = json.load(open(f"{results_path}/round_0/client_info.json"))
group = [info[str(c)]["dataset"] for c in range(len(client_data))]
print(f"{args.sim_name}: {len(group)} clientes ({', '.join(f'{d}: {group.count(d)}' for d in dict.fromkeys(group))})")


# rounds 1..N: treinamento federado

client_app = get_client_app(results_path, args.model_name, args.max_steps, args.batch_size, args.seed)
server_app = get_server_app(results_path, group, args.num_rounds, args.sil_threshold, args.kmax)

# treinamento
run_simulation(server_app=server_app,
               client_app=client_app,
               num_supernodes=len(group),
               backend_config={"client_resources": {"num_cpus": 0.25, "num_gpus": 1.0},
                               "init_args": {"_temp_dir": args.ray_tmp}})

# conferência
if not os.path.exists(f"{results_path}/clustering.json"):
    sys.exit("Simulação incompleta: a clusterização do round 1 não foi salva.")

assign = json.load(open(f"{results_path}/clustering.json"))["atribuicao"]
final_model = {j: f"{results_path}/clusters/c{j}/round_{args.num_rounds}/global_model" for j in sorted(set(assign))}
missing = [j for j, path in final_model.items() if not os.path.exists(f"{path}/{ADAPTER}")]

if missing:
    sys.exit(f"Simulação incompleta: falta o modelo final do(s) cluster(s) {missing}.")


# decisão de cada cluster

calib = {int(k): v for k, v in json.load(open(f"{results_path}/round_0/calibration.json")).items()}
labeled = {int(k): v for k, v in json.load(open(f"{results_path}/round_0/labeled.json")).items()}
base = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.float16).to(device)
tokenizer = eval_tokenizer(args.model_name)

decisions = {}
for j, path in final_model.items():
    clients = [c for c in range(len(group)) if assign[c] == j]
    scores = client_scores(base, tokenizer, path, clients, client_data, calib, labeled)
    decisions[j] = {"clientes": clients, **fit_decision(scores)}
    print(f"cluster {j}: limiar {decisions[j]['threshold']:.4f}")

json.dump(decisions, open(f"{results_path}/decision.json", "w"), indent=1)
print(f"\n{args.sim_name} terminado.")
