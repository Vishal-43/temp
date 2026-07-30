"""
HuggingFace-based translator backend for Google Colab / GPU environments.

Uses facebook/nllb-200-distilled-600M for English → Marathi translation.
This replaces the Ollama backend (translator.py) when running on Colab T4.

NLLB (No Language Left Behind) is purpose-built for translation and runs
efficiently on T4 GPU at ~50–200 tokens/sec, which is far faster than a
general-purpose LLM via Ollama.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import time
from typing import Optional

# ── Lazy imports so this file can be imported even before torch is installed ──
_tokenizer = None
_model = None
_device = None


# ─────────────────────────── Model management ────────────────────────────────

def load_model(
    model_name: str = "facebook/nllb-200-distilled-600M",
    device: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
):
    """
    Load the NLLB translation model onto GPU (if available) or CPU.
    Call this once before translation starts.

    Args:
        model_name: HuggingFace model id. Alternatives:
                    - "facebook/nllb-200-distilled-1.3B"  (better quality, slower)
                    - "Helsinki-NLP/opus-mt-en-mr"         (smaller, lower quality)
        device:     "cuda", "cpu", or None (auto-detect).
        logger:     Optional logger.
    """
    global _tokenizer, _model, _device

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    log = logger or logging.getLogger("pdf_translator")

    if device is None:
        _device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        _device = device

    log.info(f"Loading translation model '{model_name}' on {_device} ...")
    t0 = time.time()

    _tokenizer = AutoTokenizer.from_pretrained(model_name)
    _model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if _device == "cuda" else torch.float32,
    ).to(_device)
    _model.eval()

    log.info(f"Model loaded in {time.time() - t0:.1f}s")


def _ensure_model_loaded():
    if _model is None or _tokenizer is None:
        raise RuntimeError(
            "HuggingFace model not loaded. Call translator_hf.load_model() first."
        )


# ─────────────────────────── Translation ─────────────────────────────────────

# NLLB language codes
_SRC_LANG = "eng_Latn"   # English (Latin script)
_TGT_LANG = "mar_Deva"   # Marathi (Devanagari script)

# Max tokens to generate per block. Marathi text is typically longer than English.
_MAX_NEW_TOKENS = 512


def _hf_translate_batch(texts: list[str]) -> list[str]:
    """Translate a list of English strings to Marathi in one forward pass."""
    import torch

    _ensure_model_loaded()

    _tokenizer.src_lang = _SRC_LANG

    inputs = _tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    ).to(_device)

    target_lang_id = _tokenizer.convert_tokens_to_ids(_TGT_LANG)

    with torch.no_grad():
        output_tokens = _model.generate(
            **inputs,
            forced_bos_token_id=target_lang_id,
            max_new_tokens=_MAX_NEW_TOKENS,
            num_beams=4,
            early_stopping=True,
        )

    return _tokenizer.batch_decode(output_tokens, skip_special_tokens=True)


def _hf_translate_single(text: str) -> str:
    """Translate a single English string to Marathi."""
    results = _hf_translate_batch([text])
    return results[0] if results else text


# ─────────────────────────── Cache (same schema as translator.py) ─────────────


class TranslationCache:
    """SQLite cache compatible with the original translator.py cache."""

    def __init__(self, db_path: str):
        self.conn = self._connect(db_path)
        self.hits = 0
        self.misses = 0

    def _connect(self, db_path: str) -> sqlite3.Connection:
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
        row = self.conn.execute(
            "SELECT translation FROM translation_cache WHERE hash = ? AND source = ?",
            (h, text),
        ).fetchone()
        if row:
            self.hits += 1
            return row[0]
        self.misses += 1
        return None

    def set(self, text: str, translation: str):
        h = hashlib.md5(text.encode("utf-8")).hexdigest()
        self.conn.execute(
            "INSERT OR REPLACE INTO translation_cache "
            "(hash, source, translation, created_at) VALUES (?, ?, ?, ?)",
            (h, text, translation, time.time()),
        )
        self.conn.commit()

    def stats(self) -> str:
        total = self.hits + self.misses
        ratio = (self.hits / total * 100) if total > 0 else 0.0
        return f"Cache: {self.hits} hits, {self.misses} misses ({ratio:.1f}% hit rate)"

    def close(self):
        self.conn.close()


# ─────────────────────────── Public API ──────────────────────────────────────


def translate_text_block(
    block_text: str,
    model: str,          # kept for API compatibility; ignored (model loaded globally)
    cache: TranslationCache,
    logger: logging.Logger,
) -> str:
    """
    Translate a single text block, with cache lookup.
    Drop-in replacement for translator.translate_text_block().
    """
    if not block_text.strip():
        return block_text

    cached = cache.get(block_text)
    if cached is not None:
        logger.debug(f"Cache hit: {block_text[:50]!r}")
        return cached

    try:
        t0 = time.time()
        translation = _hf_translate_single(block_text)
        logger.debug(
            f"Translated [{time.time()-t0:.1f}s] len={len(block_text)}: "
            f"{block_text[:60]!r}"
        )
        cache.set(block_text, translation)
        return translation
    except Exception as e:
        logger.error(f"Translation failed for {block_text[:80]!r}: {e}")
        return block_text


def translate_blocks_batched(
    tasks: list[tuple[int, int, str]],
    cache: TranslationCache,
    logger: logging.Logger,
    batch_size: int = 16,
) -> dict[int, dict[int, str]]:
    """
    Translate all (page_num, block_id, text) tasks using GPU batching.
    Returns {page_num: {block_id: translated_text}}.

    Batching is much faster than one-by-one on a T4 GPU.
    """
    from tqdm import tqdm

    results: dict[int, dict[int, str]] = {}

    # Separate cached vs. uncached
    to_translate: list[tuple[int, int, str]] = []
    for pn, bid, text in tasks:
        if not text.strip():
            results.setdefault(pn, {})[bid] = text
            continue
        cached = cache.get(text)
        if cached is not None:
            results.setdefault(pn, {})[bid] = cached
        else:
            to_translate.append((pn, bid, text))

    logger.info(
        f"Translating {len(to_translate)} blocks "
        f"({len(tasks) - len(to_translate)} cached) in batches of {batch_size}..."
    )

    for i in tqdm(range(0, len(to_translate), batch_size), desc="Translating batches"):
        batch = to_translate[i : i + batch_size]
        texts = [t for _, _, t in batch]
        try:
            translated_texts = _hf_translate_batch(texts)
        except Exception as e:
            logger.error(f"Batch translation failed: {e}. Falling back to originals.")
            translated_texts = texts  # fallback: keep English

        for (pn, bid, original), translation in zip(batch, translated_texts):
            cache.set(original, translation)
            results.setdefault(pn, {})[bid] = translation

    logger.info(cache.stats())
    return results
