import hashlib
import logging
import re
import time
from typing import Optional

import requests

from pdf_translator import config
from pdf_translator.utils import retry

TRANSLATION_PROMPT = """Translate the following English text into natural, fluent Marathi.

Rules:
- Never summarize.
- Never omit information.
- Preserve headings formatting.
- Preserve numbering exactly as given.
- Preserve bullet lists exactly as given.
- Preserve equations exactly as given.
- Preserve units of measurement.
- Preserve proper nouns unless they have a well-known Marathi equivalent.
- Keep placeholders like {{var}}, {{name}} unchanged.
- Output ONLY the Marathi translation. No explanations, no notes, no English.

English text:
{text}"""


class TranslationCache:
    def __init__(self, db_path: str):
        self.conn = self._connect(db_path)
        self.hits = 0
        self.misses = 0

    def _connect(self, db_path: str):
        import sqlite3
        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS translation_cache (
                hash TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                translation TEXT NOT NULL,
                created_at REAL NOT NULL
            )
        """)
        conn.commit()
        return conn

    def get(self, text: str) -> Optional[str]:
        h = hashlib.md5(text.encode("utf-8")).hexdigest()
        cursor = self.conn.execute(
            "SELECT translation FROM translation_cache WHERE hash = ? AND source = ?",
            (h, text),
        )
        row = cursor.fetchone()
        if row:
            self.hits += 1
            return row[0]
        self.misses += 1
        return None

    def set(self, text: str, translation: str):
        h = hashlib.md5(text.encode("utf-8")).hexdigest()
        self.conn.execute(
            "INSERT OR REPLACE INTO translation_cache (hash, source, translation, created_at) VALUES (?, ?, ?, ?)",
            (h, text, translation, time.time()),
        )
        self.conn.commit()

    def stats(self) -> str:
        total = self.hits + self.misses
        ratio = (self.hits / total * 100) if total > 0 else 0
        return f"Cache: {self.hits} hits, {self.misses} misses ({ratio:.1f}% hit rate)"

    def close(self):
        self.conn.close()


def _clean_translation(text: str) -> str:
    return text.strip().strip('"\'')


@retry(max_attempts=config.MAX_RETRIES, delay=1.0, backoff=2.0)
def _ollama_translate(text: str, model: str, logger: logging.Logger) -> str:
    start = time.time()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a professional translator. Output only the translated Marathi text."},
            {"role": "user", "content": TRANSLATION_PROMPT.format(text=text)},
        ],
        "stream": False,
        "options": {
            "temperature": config.TEMPERATURE,
            "num_predict": config.MAX_TOKENS,
        },
    }

    response = requests.post(
        f"{config.OLLAMA_SERVER}/api/chat",
        json=payload,
        timeout=config.TIMEOUT,
    )
    response.raise_for_status()
    result = response.json()
    content = result.get("message", {}).get("content", "")
    elapsed = time.time() - start
    logger.debug(f"Translate [{elapsed:.1f}s] len={len(text)}: {text[:60]!r}")
    return _clean_translation(content)


def translate_text_block(
    block_text: str,
    model: str,
    cache: TranslationCache,
    logger: logging.Logger,
) -> str:
    if not block_text.strip():
        return block_text

    cached = cache.get(block_text)
    if cached is not None:
        logger.debug(f"Cache hit: {block_text[:50]!r}")
        return cached

    try:
        translation = _ollama_translate(block_text, model, logger)
        cache.set(block_text, translation)
        return translation
    except Exception as e:
        logger.error(f"Translation failed for {block_text[:80]!r}: {e}")
        return block_text
