"""
Definição do cliente.

A cada round o servidor envia ao cliente:
    - os pesos do adapter LoRA do seu cluster
    - a configuração do round - número do round e taxa de aprendizado

O cliente treina a partir desses pesos com os seus próprios dados e devolve 
os pesos treinados, o número de janelas e as métricas do round.
"""

import warnings

from datasets import Dataset
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context

from utils import train_client

warnings.filterwarnings("ignore")


class LLMClient(NumPyClient):

    """Definição de um cliente."""

    def __init__(self, cid, results_path, model_name, max_steps, batch_size, seed):

        self.cid = cid
        self.results_path = results_path
        self.model_name = model_name
        self.max_steps = max_steps
        self.batch_size = batch_size
        self.seed = seed

    def fit(self, parameters, config):

        """
        Treino local de um round no cliente.
        Retorna, além dos pesos treinados, o número de janelas de treino e as métricas do round.
        """

        client_dataset = Dataset.load_from_disk(f"{self.results_path}/round_0/client_{self.cid}")

        parameters, metrics = train_client(client_dataset,
                                           parameters,
                                           f"{self.results_path}/round_0/global_model",
                                           self.model_name,
                                           self.max_steps, 
                                           config["lr"],
                                           self.batch_size,
                                           self.seed,
                                           config["current_round"])

        return parameters, len(client_dataset), {"cliente": self.cid, **metrics}


def get_client_app(results_path, model_name, max_steps, batch_size, seed):

    """Cria o ClientApp com a configuração fixa dos clientes."""

    def client_fn(context: Context):

        """Cria o cliente."""

        cid = int(context.node_config["partition-id"])

        return LLMClient(cid, results_path, model_name, max_steps, batch_size, seed).to_client()

    return ClientApp(client_fn=client_fn)
