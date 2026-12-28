"""
Definição do servidor.

FedAvg para cada cluster, com clusterização dos clientes no round 1.
"""

import json

import pandas as pd
from flwr.common import Context, FitIns, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg
from flwr.server.strategy.aggregate import aggregate

from utils import cluster_clients, cosine_learning_rate, load_parameters, save_parameters


class FedCluster(FedAvg):

    def __init__(self, results_path, group, sil_threshold, kmax, **kwargs):

        """Define o Servidor."""

        self.results_path = results_path
        self.initial_path = f"{results_path}/round_0/global_model"
        self.names, initial = load_parameters(self.initial_path)          # nomes das matrizes e pesos iniciais

        # informações do cluster
        self.group = group
        self.num_clients = len(group)
        self.sil_threshold = sil_threshold
        self.kmax = kmax

        self.models = {0: initial}                                          # modelo de cada cluster
        self.assign = [0] * self.num_clients                                # cluster de cada cliente
        self.client_of = {}                                                 # id do nó no Flower -> número do cliente
        self.history = []                                                   # métricas de cada cliente em cada round

        super().__init__(initial_parameters=ndarrays_to_parameters(initial),
                         fraction_fit=1.0,                                  # todos os clientes treinam em todo round
                         fraction_evaluate=0.0,                             # sem avaliação federada durante o treino
                         min_available_clients=self.num_clients,
                         **kwargs)

    def configure_fit(self, server_round, parameters, client_manager):

        """
        Todos os clientes treinam em todo round.
        """

        config = self.on_fit_config_fn(server_round)
        clients = client_manager.sample(num_clients=self.num_clients, min_num_clients=self.num_clients)
        fit_ins = {j: FitIns(ndarrays_to_parameters(m), config) for j, m in self.models.items()}

        return [(client, fit_ins[self.cluster_of(client)]) for client in clients]

    def cluster_of(self, client):

        """Cluster do cliente."""

        c = self.client_of.get(client.cid)

        return 0 if c is None else self.assign[c]

    def aggregate_fit(self, server_round, results, failures):

        """Clusterização e FedAvg dentro de cada cluster."""

        if failures:
            raise RuntimeError(f"round {server_round}: {len(failures)} cliente(s) falharam: {failures}")

        # pesos treinados, número de janelas e métricas de cada cliente, na ordem dos clientes
        trained, num_examples = [None] * self.num_clients, [0] * self.num_clients
        for client, fit_res in sorted(results, key=lambda x: int(x[1].metrics["cliente"])):
            m = fit_res.metrics
            c = int(m["cliente"])
            self.client_of[client.cid] = c
            trained[c] = parameters_to_ndarrays(fit_res.parameters)
            num_examples[c] = fit_res.num_examples
            self.history.append({"round": server_round, "cliente": c, "dataset": self.group[c], "perda": m["perda"],
                                 "tempo_treino_s": m["tempo_treino_s"], "pico_memoria_mb": m["pico_memoria_mb"]})
            print(f"round {server_round} | cliente {c} ({self.group[c]}) | perda {m['perda']:.4f} | "
                  f"treino {m['tempo_treino_s']:.1f} s | pico de memória {m['pico_memoria_mb']:.0f} MB")
        pd.DataFrame(self.history).to_csv(f"{self.results_path}/client_metrics.csv", index=False)

        # cluster dos clientes - round 1
        if server_round == 1:
            self.assign, sil = cluster_clients(trained, self.models[0], self.names, self.sil_threshold, self.kmax)
            json.dump({"atribuicao": self.assign, "grupo": self.group, "silhueta_por_k": sil},
                      open(f"{self.results_path}/clustering.json", "w"), indent=1)
            print(f"clusterização: {len(set(self.assign))} cluster(s) | "
                  f"silhuetas {({k: round(v, 3) for k, v in sil.items()})} | atribuição {self.assign}")

        # FedAvg dentro de cada cluster
        for j in sorted(set(self.assign)):
            members = [c for c in range(self.num_clients) if self.assign[c] == j]
            self.models[j] = aggregate([(trained[c], num_examples[c]) for c in members])
            save_parameters(self.models[j], self.names,
                            f"{self.results_path}/clusters/c{j}/round_{server_round}/global_model", self.initial_path)

        return ndarrays_to_parameters(self.models[0]), {}


def get_server_app(results_path, group, num_rounds, sil_threshold, kmax):

    """Cria o ServerApp."""

    def fit_config(server_round):

        """Configuração de cada round enviada aos clientes."""

        return {"current_round": server_round, "lr": cosine_learning_rate(server_round, num_rounds)}

    def server_fn(context: Context):

        strategy = FedCluster(results_path, group, sil_threshold, kmax, on_fit_config_fn=fit_config)

        return ServerAppComponents(strategy=strategy, config=ServerConfig(num_rounds=num_rounds))

    return ServerApp(server_fn=server_fn)
