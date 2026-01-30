"""Application Configuration."""
import os
from dotenv import load_dotenv

load_dotenv()

# =================================
# Environment Variables (from .env)
# =================================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

# Models (configurable via .env)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
VISION_MODEL = os.getenv("VISION_MODEL", "gpt-4o-mini")

# Image Processing
EXTRACT_IMAGES = os.getenv("EXTRACT_IMAGES", "false").lower() == "true"
USE_VISION_API = os.getenv("USE_VISION_API", "false").lower() == "true"
OCR_LANGUAGE = os.getenv("OCR_LANGUAGE", "eng+vie")

# =================================
# Application Constants
# =================================
COLLECTION_NAME = "enterprise_rag"

# Embedding dimensions (phải match với model)
# text-embedding-3-large: 3072
# text-embedding-3-small: 1536
# text-embedding-ada-002: 1536
EMBEDDING_DIMENSIONS = 3072

# LLM settings
LLM_TEMPERATURE = 0
LLM_MAX_TOKENS = 2048

# Chunking Defaults
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_CHUNKING_STRATEGY = "semantic"

# Retrieval
DEFAULT_TOP_K = 5
