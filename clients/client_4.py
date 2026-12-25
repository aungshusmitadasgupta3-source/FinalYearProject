import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import flwr as fl
from clients.fl_client import NIDSClient


def get_client(model_name: str = "mlp") -> NIDSClient:
    return NIDSClient(client_id=4, model_name=model_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="mlp")
    args = parser.parse_args()
    fl.client.start_client(server_address="127.0.0.1:8080", client=get_client(args.model).to_client())