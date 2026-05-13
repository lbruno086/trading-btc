import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Anthropic
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
MODEL_ID = "claude-sonnet-4-6"

# Data
DATA_TICKER = "BTC-USD"
DATA_PERIOD = "5y"
DATA_INTERVAL = "1d"

# Loop control
MAX_ITERATIONS = 20
MAPE_THRESHOLD = 0.50   # stop when MAPE < this value
TIMEOUT_SECONDS = 120   # max execution time per experiment

# Paths
BASE_DIR = Path(__file__).parent
EXPERIMENTS_DIR = BASE_DIR / "experiments"
DATA_DIR = BASE_DIR / "data"

# Train/test split (temporal, no shuffling)
TEST_SIZE = 0.20
