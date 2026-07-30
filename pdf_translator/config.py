import os


MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b-instruct")
OLLAMA_SERVER = os.environ.get("OLLAMA_SERVER", "http://localhost:11434")
TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "120"))
TEMPERATURE = float(os.environ.get("OLLAMA_TEMPERATURE", "0.1"))
MAX_TOKENS = int(os.environ.get("OLLAMA_MAX_TOKENS", "2048"))

CACHE_DB = os.environ.get("TRANSLATION_CACHE", "translation_cache.db")

FONT_PATH = os.environ.get("MARATHI_FONT", "")
FONT_SIZE_SCALE = float(os.environ.get("FONT_SIZE_SCALE", "0.88"))

NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "3"))
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "3"))

MIN_FONT_SIZE = float(os.environ.get("MIN_FONT_SIZE", "4.0"))

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
