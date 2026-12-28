"""
Funções gerais utilizadas no treinamento e na avaliação.

Divididas em:
    1. Dados dos clientes      -> split_data
    2. Modelo e treino local   -> initialize_model, get_parameters, set_parameters, cosine_learning_rate, train_client
    3. Servidor                -> load_parameters, save_parameters, cluster_clients
    4. Notas de anomalia       -> eval_tokenizer, score_texts, score_with_adapter (5 notas por janela)
    5. Decisão federada        -> client_scores, fit_decision, combined_score (pesos das notas + limiar)
    6. Métricas                -> pauc, f1_at, f1_1pct
"""

# importação

import gc
import json
import math
import os
import shutil
import tempfile

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, silhouette_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments
from safetensors.torch import load_file, save_file


EOS = "<|endoftext|>"
ADAPTER = "adapter_model.safetensors"
SPLITTER = " ;-; "   # separador das linhas de log dentro de uma janela
SCORES = ["erro_top1", "nll_media", "nll_top10", "nll_pior_linha", "erro_pior_linha"]


# 1. dados do cliente

def split_data(dataset_paths, clients_per_dataset, n_train, n_cal, n_labeled, seed, save_dir):

    """
    Define os clientes e divide os dados:
        - n_train janelas normais de treino
        - n_cal janelas normais de calibração
        - n_labeled anomalias rotuladas
    Devolve a lista com o dataset de cada cliente.
    """

    random = np.random.default_rng(seed)

    calib, labeled, info = {}, {}, {}
    c = 0

    for path in dataset_paths:

        pool = DatasetDict.load_from_disk(f"{path}/tokenized")["train"]
        idx = random.choice(len(pool), size=clients_per_dataset * (n_train + n_cal), replace=False)
        val = pd.read_csv(f"{path}/val.csv", usecols=["Content", "Label"])
        anomalies = val[val["Label"] == 1]
        pick = random.choice(len(anomalies), size=clients_per_dataset * n_labeled, replace=False)

        for i in range(clients_per_dataset):

            block = idx[i * (n_train + n_cal):(i + 1) * (n_train + n_cal)]
            pool.select(block[:n_train].tolist()).save_to_disk(f"{save_dir}/client_{c}")
            calib[c] = [t.replace(EOS, "") for t in pool.select(block[n_train:].tolist())["text"]]
            rows = anomalies.iloc[pick[i * n_labeled:(i + 1) * n_labeled]]
            labeled[c] = rows["Content"].astype(str).tolist()
            info[c] = {"dataset": os.path.basename(path.rstrip("/")), "dataset_path": path}
            c += 1

    json.dump(calib, open(f"{save_dir}/calibration.json", "w"), ensure_ascii=False)
    json.dump(labeled, open(f"{save_dir}/labeled.json", "w"), ensure_ascii=False, indent=1)
    json.dump(info, open(f"{save_dir}/client_info.json", "w"), indent=1)

    return [Dataset.load_from_disk(f"{save_dir}/client_{i}") for i in range(c)]


# 2. modelo e treino local

def initialize_model(model_name, lora_rank, save_dir):

    """Inicia o modelo e define as configurações do Adapter LoRA inicial."""

    model = AutoModelForCausalLM.from_pretrained(model_name)
    model = get_peft_model(model, LoraConfig(r=lora_rank,
                                             lora_alpha=2 * lora_rank,
                                             lora_dropout=0.1))
    model.save_pretrained(save_dir)


def get_parameters(model):

    """Devolve os pesos do LoRA do modelo."""

    state = get_peft_model_state_dict(model)

    return [state[k].detach().float().cpu().numpy() for k in sorted(state)]


def set_parameters(model, parameters):

    """Altera os pesos do LoRA do modelo."""

    names = sorted(get_peft_model_state_dict(model))
    result = set_peft_model_state_dict(model, {k: torch.from_numpy(p) for k, p in zip(names, parameters)})

    if result.unexpected_keys:
        raise ValueError(f"pesos sem lugar no modelo: {result.unexpected_keys}")


def cosine_learning_rate(current_round, total_rounds, initial_lr=1e-3, min_lr=1e-5):

    """Taxa de aprendizado por cosseno de cada round"""

    return min_lr + 0.5 * (initial_lr - min_lr) * (1 + math.cos(math.pi * current_round / total_rounds))


def train_client(client_dataset, parameters, initial_dir, model_name, max_steps, lr, batch_size, seed, current_round):

    """Realiza o treino local de um cliente."""

    client_dataset = client_dataset.shuffle(seed=seed * 1000 + current_round)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    quant = BitsAndBytesConfig(load_in_4bit=True,
                               bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, quantization_config=quant)
    model = PeftModel.from_pretrained(model, initial_dir, is_trainable=True)
    set_parameters(model, parameters) # pesos recebidos do servidor
    torch.cuda.reset_peak_memory_stats()

    with tempfile.TemporaryDirectory() as tmp: # pasta temporária do trainer

        args = TrainingArguments(output_dir=tmp,
                                 logging_steps=max_steps,
                                 learning_rate=lr,
                                 weight_decay=0.01,
                                 max_steps=max_steps,
                                 per_device_train_batch_size=batch_size,
                                 save_steps=1000,
                                 eval_strategy="no",
                                 fp16=torch.cuda.is_available(),
                                 optim="paged_adamw_8bit", # otimizador de 8 bits
                                 lr_scheduler_type="constant", # fixo dentro do próprio round
                                 seed=seed,
                                 data_seed=seed,
                                 report_to=[])

        result = Trainer(model=model, args=args, train_dataset=client_dataset, tokenizer=tokenizer).train()

    parameters = get_parameters(model)
    metrics = {"perda": float(result.training_loss),
               "tempo_treino_s": float(result.metrics["train_runtime"]),
               "pico_memoria_mb": torch.cuda.max_memory_allocated() / 1024 ** 2}

    # libera a GPU para o próximo cliente
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return parameters, metrics


# 3. servidor

def load_parameters(path):

    """Carrega um adapter salvo em disco."""

    state = load_file(f"{path}/{ADAPTER}")
    names = sorted(state)

    return names, [state[k].float().numpy() for k in names]


def save_parameters(parameters, names, output_dir, initial_dir):

    """
    Salva uma lista de pesos como adapter do PEFT.
    """

    shutil.copytree(initial_dir, output_dir, dirs_exist_ok=True)
    save_file({k: torch.from_numpy(np.ascontiguousarray(p)) for k, p in zip(names, parameters)},
              f"{output_dir}/{ADAPTER}", metadata={"format": "pt"})


def cluster_clients(trained, initial, names, sil_threshold, kmax):

    """Clusterização hierárquica."""

    n = len(trained)
    if n < 3: # a silhueta precisa de pelo menos 3 clientes
        return [0] * n, {}

    B = [i for i, name in enumerate(names) if "lora_B" in name]
    X = np.stack([np.concatenate([(p[i] - initial[i]).ravel() for i in B]) for p in trained])
    X = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)

    D = np.clip(1 - X @ X.T, 0, None) # distância de cosseno
    np.fill_diagonal(D, 0)
    D = (D + D.T) / 2
    tree = linkage(squareform(D, checks=False), "average")

    sil = {}
    for k in range(2, min(kmax, n - 1) + 1):
        labels = fcluster(tree, k, "maxclust")
        if len(set(labels)) > 1:
            sil[k] = float(silhouette_score(D, labels, metric="precomputed"))

    best = max(sil, key=sil.get)
    labels = fcluster(tree, best, "maxclust") if sil[best] >= sil_threshold else np.zeros(n, dtype=int)

    order = {}
    assign = [order.setdefault(label, len(order)) for label in labels]

    return assign, sil


# 4. notas de anomalia

def eval_tokenizer(model_name):

    """Tokenizador da avaliação"""

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    return tokenizer


def _line_ids(text, offsets):

    """Índice da linha de log de cada token"""

    starts, pos = [0], 0
    while (pos := text.find(SPLITTER, pos)) >= 0:
        pos += len(SPLITTER)
        starts.append(pos)

    return np.searchsorted(np.array(starts), np.array([o[0] for o in offsets]), side="right") - 1


@torch.inference_mode()
def score_texts(model, tok, texts, batch_size=16):

    """
    5 notas por janela (maior = mais anômala):
        erro_top1       1 - fração de tokens acertados no top-1
        nll_media       perda média por token
        nll_top10       média das 10 maiores perdas da janela
        nll_pior_linha  maior perda média entre as linhas da janela
        erro_pior_linha maior taxa de erro top-1 entre as linhas
    Devolve um DataFrame.
    """

    device = next(model.parameters()).device
    order = np.argsort([len(t) for t in texts])
    out = [None] * len(texts)

    for s in range(0, len(texts), batch_size):

        idx = order[s:s + batch_size]
        batch = [texts[i] for i in idx]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024,
                  return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")
        enc = {k: v.to(device) for k, v in enc.items()}

        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                       position_ids=pos).logits[:, :-1].float()
        target = enc["input_ids"][:, 1:]
        valid = (enc["attention_mask"][:, 1:] == 1).cpu().numpy()
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), target, reduction="none").cpu().numpy()
        err = (logits.argmax(-1) != target).float().cpu().numpy()

        for b, i in enumerate(idx):
            n, e = nll[b][valid[b]], err[b][valid[b]]
            if len(n) == 0:
                out[i] = dict.fromkeys(SCORES, 0.0)
                continue
            line = _line_ids(batch[b], offsets[b, 1:][torch.from_numpy(valid[b])].tolist())
            out[i] = {"erro_top1": e.mean(), "nll_media": n.mean(), "nll_top10": np.sort(n)[-10:].mean(),
                      "nll_pior_linha": pd.Series(n).groupby(line).mean().max(),
                      "erro_pior_linha": pd.Series(e).groupby(line).mean().max()}

    return pd.DataFrame(out)


def score_with_adapter(base, tok, adapter_path, texts):

    """Notas das janelas com o modelo base + adapter."""

    model = PeftModel.from_pretrained(base, adapter_path).eval()
    try:
        return score_texts(model, tok, texts)
    finally:
        model.unload()


# 5. decisão federada

def client_scores(base, tok, adapter_path, clients, client_data, calib, labeled):

    """
    Notas das janelas locais de cada cliente com o modelo do seu cluster.
    """

    texts, meta = [], []
    for c in clients:
        train_texts = [t.replace(EOS, "") for t in client_data[c]["text"]]
        for tipo, tx in (("treino", train_texts), ("calib", calib[c]), ("anomalia", labeled[c])):
            texts += tx
            meta += [(c, tipo)] * len(tx)

    scores = score_with_adapter(base, tok, adapter_path, texts)
    scores["cliente"], scores["tipo"] = [m[0] for m in meta], [m[1] for m in meta]

    return scores


def f1_prev_threshold(calib, anomalies, prevalence=0.01):

    """
    Limiar (threshold) que maximiza o F1 esperado.
    """

    best, threshold = -1, float(anomalies.max())
    for t in np.unique(anomalies):
        tpr, fpr = (anomalies >= t).mean(), (calib >= t).mean()
        f1 = 2 * prevalence * tpr / (prevalence * tpr + prevalence + (1 - prevalence) * fpr)
        if f1 > best:
            best, threshold = f1, float(t)

    return threshold


def fit_decision(scores):

    """
    Decisão de um cluster, a partir das notas dos seus clientes.
    Cada cliente compartilha só estatísticas e notas, nunca as janelas:
        1. padronização comum: média e desvio das notas das normais de treino;
        2. cada cliente ajusta uma regressão logística: suas normais de treino x suas anomalias
           rotuladas, o servidor faz a média dos pesos e do intercepto -> nota combinada;
        3. Limiar (threshold): F1 esperado com 1% de anomalias.
    """

    clients = sorted(scores["cliente"].unique())
    normal = {c: scores[(scores.cliente == c) & (scores.tipo == "treino")][SCORES].values for c in clients}

    n = sum(len(v) for v in normal.values())
    mean = sum(v.sum(0) for v in normal.values()) / n
    std = np.sqrt(np.clip(sum((v ** 2).sum(0) for v in normal.values()) / n - mean ** 2, 0, None))
    std = np.where(std > 1e-8, std, 1.0)

    weights, intercepts = [], []
    for c in clients:
        anom = scores[(scores.cliente == c) & (scores.tipo == "anomalia")][SCORES].values
        X = (np.vstack([normal[c], anom]) - mean) / std
        y = np.r_[np.zeros(len(normal[c])), np.ones(len(anom))]
        lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(X, y)
        weights.append(lr.coef_[0])
        intercepts.append(float(lr.intercept_[0]))

    decision = {"media": mean.tolist(), "desvio": std.tolist(), "pesos": np.mean(weights, 0).tolist(),
                "intercepto": float(np.mean(intercepts))}
    calib = combined_score(scores[scores.tipo == "calib"], decision)
    anom = combined_score(scores[scores.tipo == "anomalia"], decision)
    decision["threshold"] = f1_prev_threshold(calib, anom)

    return decision


def combined_score(scores, decision):

    """Nota combinada."""

    z = (scores[SCORES].values - np.array(decision["media"])) / np.array(decision["desvio"])

    return z @ np.array(decision["pesos"]) + decision["intercepto"]


# 6. métricas

def pauc(y, s, max_fpr=0.05):

    """AUROC parcial normalizada."""

    fpr, tpr, _ = roc_curve(y, s)
    stop = np.searchsorted(fpr, max_fpr, "right")

    return float(np.trapz(np.r_[tpr[:stop], np.interp(max_fpr, fpr, tpr)], np.r_[fpr[:stop], max_fpr]) / max_fpr)


def f1_at(y, pred):

    """Precisão, recall, F1 e FPR de uma decisão binária."""

    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return precision, recall, f1, fp / max(int((y == 0).sum()), 1)


def f1_1pct(y, pred, n_rep=200, seed=0):

    """F1 médio em subamostras com 1% de anomalias."""

    rng = np.random.default_rng(seed)
    anom, normal = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    k = max(1, int(round(0.01 / 0.99 * len(normal))))
    subs = [np.r_[rng.choice(anom, k, replace=False), normal] for _ in range(n_rep)]

    return float(np.mean([f1_at(y[ix], pred[ix])[2] for ix in subs]))
