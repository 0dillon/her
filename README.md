# WhatsApp Style-Matched RAG Chatbot

A zero-dependency Retrieval-Augmented Generation (RAG) terminal chatbot implemented strictly with the Python standard library. It parses an exported WhatsApp conversation (`chat.txt`), builds an in-memory TF-IDF index over historical exchanges, extracts quantitative texting-style metrics, and uses an LLM (or retrieval fallback) to generate short, style-aligned replies.

## Architecture

The pipeline is split across three modules:

1. **Parsing & Anonymization (`parser.py`)**
   - Reads `chat.txt` (UTF-8) and strips WhatsApp timestamp prefixes in both dash (`12/05/2026, 10:42 - `) and bracketed (`[12/05/2026, 10:42:15]` / 12-hour AM/PM) formats, including multi-line messages.
   - Removes `<... omitted>` media placeholders, system/encryption/deleted-message notices, URLs, email addresses, and phone-like sequences with 7 or more digits.
   - Identifies the two most frequent senders and remaps them to `You` and `Her`, clearing the raw sender mappings immediately so real names are not retained in the returned structures.
   - Merges consecutive burst messages from the same sender into single conversational turns (`Turn`), builds adjacent `(You -> Her)` pairs (`ExchangePair`), and computes a `StyleProfile` for `Her` (average character/word length, lowercase turn ratio, top 10 non-stopword tokens, and top 5 emojis).

2. **TF-IDF Retrieval (`retriever.py`)**
   - `ChatRetriever` indexes the `You` side of every `(You -> Her)` pair using word unigrams and bigrams.
   - Computes sublinear term frequency ($1 + \ln(\text{tf})$), smooth inverse document frequency ($\ln((1 + N) / (1 + \text{df})) + 1$), and L2-normalized vectors stored in an inverted postings map.
   - Ranks historical pairs by cosine similarity against the input query. When a query has no vocabulary overlap with the index, it falls back to character 3-gram cosine similarity.
   - Prevents repeating the immediately preceding reply (`_last_reply`) when alternative matches exist, and in retrieval-only fallback mode breaks near-ties ($\ge 90\%$ of the top score) in favor of replies closest to `Her`'s average word count.

3. **Prompting & Generation (`chat.py`)**
   - Loads `chat.txt` via `parse_chat`, builds `ChatRetriever`, and prints a startup summary (total turns parsed, pairs indexed, vocabulary size, active generation backend, and `Her` style metrics).
   - On each turn, retrieves the top-3 closest historical exchanges via `retriever.retrieve(user_message, top_k=3)`.
   - Combines the extracted style constraints, the top-3 snippets (as tone/slang references only, instructing the model not to copy names, places, or unrelated events), and the latest user message into a single prompt.
   - Sends the request using `urllib.request` and `json` to one of the configured backends, or falls back to `retriever.respond(user_message, top_k=3)` if no backend is configured or a request fails.

## Repository Structure

```text
.
├── parser.py        # WhatsApp export cleaner, anonymizer, pair builder, and style profiler
├── retriever.py     # From-scratch TF-IDF + cosine-similarity search engine (with char-3gram fallback)
├── chat.py          # Interactive CLI loop and standard-library LLM API client
├── .gitignore       # Excludes private chat.txt, bytecode, and local env files
└── README.md
```

> **Note:** `chat.txt` is intentionally ignored via `.gitignore` and is not included in the repository. Place your own exported WhatsApp `chat.txt` in the project root before running.

## Requirements

- Python 3.10+ (standard library only; no `pip install` or external packages required)
- One of:
  - A Gemini API key (`GEMINI_API_KEY`), or
  - A running local [Ollama](https://ollama.com/) instance (`USE_OLLAMA=1`), or
  - Neither (runs in pure TF-IDF retrieval fallback mode)

## Usage

1. Export a 1-on-1 WhatsApp chat (without media) and save it as `chat.txt` in the repository root.
2. Configure a generation backend (optional):

   **PowerShell (Gemini API):**
   ```powershell
   $env:GEMINI_API_KEY="your-api-key"
   python chat.py
   ```

   **PowerShell (Local Ollama):**
   ```powershell
   $env:USE_OLLAMA="1"
   $env:OLLAMA_MODEL="llama3.2"   # optional, defaults to llama3.2
   python chat.py
   ```

   **macOS / Linux (Gemini API):**
   ```bash
   export GEMINI_API_KEY="your-api-key"
   python3 chat.py
   ```

3. Type messages at the `You: ` prompt. Enter `exit` or `quit` (or press `Ctrl+C`) to stop.

## Configuration

| Environment Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | unset | Enables Gemini REST generation (`gemini-3.5-flash-lite`) via `x-goog-api-key`. |
| `USE_OLLAMA` | unset | Set to `1` to route generation to `http://localhost:11434/api/generate`. |
| `OLLAMA_MODEL` | `llama3.2` | Model name passed to Ollama when `USE_OLLAMA=1`. |
