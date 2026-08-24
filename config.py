from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
HR_POLICY_FILE = PROJECT_ROOT / "hr_policies.txt"
QDRANT_PATH = PROJECT_ROOT / "qdrant_data"
COLLECTION_NAME = "hr_policies"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

TOP_K = 4

OPENAI_MODEL = "gpt-4o-mini"
