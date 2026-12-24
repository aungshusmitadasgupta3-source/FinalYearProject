import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import flwr as fl
from clients.fl_client import NIDSClient

def get_client() -> NIDSClient:
    return NIDSClient(client_id=3)  # Change 1 -> 2, 3, 4, 5 in each respective file

if __name__ == "__main__":
    fl.client.start_client(server_address="127.0.0.1:8080", client=get_client().to_client())