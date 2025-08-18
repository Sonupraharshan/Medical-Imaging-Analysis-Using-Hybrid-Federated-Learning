import os

# ==== DATASET ====
DATASET_NAME = "WESAD"              # name for reference
RAW_DIR = "data/raw/WESAD"
PROCESSED_DIR = "data/processed"
CLIENTS_DIR = os.path.join(PROCESSED_DIR, "clients")

# ==== FEDERATED SETUP ====
NUM_CLIENTS = 5                    # number of clients
PARTITION_TYPE = "iid"              # "iid" or "noniid"
COMM_ROUNDS = 5                   # FedAvg & CFL rounds
LOCAL_EPOCHS = 2                    # local training epochs
BATCH_SIZE = 32                     # batch size
LEARNING_RATE = 0.001               # learning rate for classical models

# ==== CFL CONFIG ====
N_CLUSTERS = 2                      # clusters for CFL

# ==== QFL CONFIG ====
QFL_COMM_ROUNDS = 2
QFL_LOCAL_EPOCHS = 1
QFL_BATCH_SIZE = 8
QFL_LR = 0.05
QFL_N_LAYERS = 1
QFL_N_QUBITS = 4               # default = input_dim

# ==== OUTPUT DIRECTORIES ====
RESULTS_DIR = "results"
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
LOGS_DIR = os.path.join(RESULTS_DIR, "logs")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")

# create folders automatically
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
