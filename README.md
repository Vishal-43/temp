# PDF Translator (English → Marathi)

Translate OCR-based PDF books from English to Marathi using a local Ollama model while preserving the original layout (images, tables, charts, headers, footers, page numbers).

## Requirements

- Python 3.12+
- [Ollama](https://ollama.ai/) running locally with a model pulled

## Installation

```bash
pip install -r requirements.txt
```

Install a Devanagari font for Marathi rendering:

```bash
# Debian/Ubuntu
sudo apt install fonts-noto-cjk

# Download manually from Google Fonts:
# https://fonts.google.com/noto/specimen/Noto+Sans+Devanagari
# Place the .ttf file in ~/.fonts/ and run fc-cache -f -v
```

Pull a translation-suitable model:

```bash
ollama pull qwen2.5:7b-instruct
```

## Usage

```bash
python pdf_translator/main.py input.pdf output.pdf
```

### Options

| Argument | Default | Description |
|---|---|---|
| `--model` | `qwen2.5:7b-instruct` | Ollama model name |
| `--workers` | `3` | Parallel translation workers |
| `--cache` | `translation_cache.db` | SQLite cache path |
| `--font` | (auto-search) | Path to Marathi TTF font |
| `--font-size-scale` | `0.88` | Scale factor for Marathi text |
| `--start-page` | first | First page (1-indexed) |
| `--end-page` | last | Last page (exclusive) |
| `--log-level` | `INFO` | DEBUG, INFO, WARNING, ERROR |

### Examples

Translate an entire book:

```bash
python pdf_translator/main.py book.pdf book-mr.pdf --model qwen2.5:7b-instruct --workers 4
```

Translate a specific page range with a custom font:

```bash
python pdf_translator/main.py book.pdf book-mr.pdf \
  --start-page 10 --end-page 50 \
  --font ~/fonts/NotoSansDevanagari-Regular.ttf \
  --font-size-scale 0.85
```

## Architecture

```
pdf_translator/
├── __init__.py
├── config.py       # Settings, environment variables
├── utils.py        # Logging, retry, progress
├── extractor.py    # PDF text, images, tables, drawings
├── translator.py   # Ollama API + SQLite cache
├── layout.py       # Font scaling, overflow detection
├── renderer.py     # Output PDF construction
└── main.py         # CLI entry point, orchestration
```

## How it works

1. **Extraction** – each page is analysed for text blocks (with font, position, alignment), images, vector drawings, and tables.
2. **Translation** – text blocks are sent to Ollama for English→Marathi translation. Identical text is cached in SQLite to avoid repeated API calls.
3. **Rendering** – a new PDF is built with the same page dimensions, original images and drawings inserted back, and translated text placed at original coordinates. Font size is automatically reduced if Marathi text overflows its bounding box.

## Error handling

- Failed translations are retried 3 times.
- If all retries fail, the original English text is inserted and processing continues.
- Errors are logged with page number, block ID, and translation time.

## Configuration via environment variables

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:7b-instruct` | Model name |
| `OLLAMA_SERVER` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_TIMEOUT` | `120` | Request timeout (seconds) |
| `OLLAMA_TEMPERATURE` | `0.1` | Model temperature |
| `OLLAMA_MAX_TOKENS` | `2048` | Max tokens per response |
| `TRANSLATION_CACHE` | `translation_cache.db` | Cache DB path |
| `MARATHI_FONT` | (auto) | Path to Devanagari font |
| `FONT_SIZE_SCALE` | `0.88` | Font scale factor |
| `NUM_WORKERS` | `3` | Parallel workers |
| `LOG_LEVEL` | `INFO` | Logging level |
# temp
# temp
# temp
