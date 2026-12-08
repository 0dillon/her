"""Interactive terminal RAG chatbot with standard-library LLM generation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.request

from parser import ExchangePair, ParsedChat, StyleProfile, parse_chat
from retriever import ChatRetriever


EXIT_COMMANDS = {"exit", "quit", ":q", "/exit", "/quit"}
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
DEFAULT_OLLAMA_MODEL = "llama3.2"
OLLAMA_URL = "http://localhost:11434/api/generate"


# --- Console & Environment Helpers ---


def _configure_console_utf8() -> None:
    """Ensure UTF-8 terminal output on Windows so emojis print cleanly."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except OSError:
                pass


def _active_backend_label() -> str:
    """Return a human-readable label for the configured generation backend."""
    if os.environ.get("USE_OLLAMA", "").strip() == "1":
        model = os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip()
        return f"Ollama ({model} @ localhost:11434)"
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return "Gemini API (gemini-3.5-flash-lite via GEMINI_API_KEY)"
    return "None configured (set GEMINI_API_KEY or USE_OLLAMA=1; using retrieval fallback)"


# --- Prompt Construction ---


def _build_system_prompt(profile: StyleProfile) -> str:
    """Build a concise style-matching system prompt from Her's profile."""
    top_words = ", ".join(word for word, _ in profile.top_words[:8]) or "casual everyday words"
    top_emojis = " ".join(emoji for emoji, _ in profile.top_emojis[:5]) or "none"
    casing_rule = (
        "mostly all-lowercase with minimal punctuation"
        if profile.lowercase_ratio >= 0.65
        else "natural mixed-case texting"
    )
    target_words = max(2, round(profile.avg_words)) if profile.avg_words > 0 else 8

    return (
        "You are replying in a casual 1-on-1 chat as 'Her'. "
        "Reply naturally and briefly to the user's latest message.\n"
        f"Match this extracted texting style: ~{target_words} words on average "
        f"({profile.avg_chars:.0f} chars), {profile.lowercase_ratio * 100:.0f}% lowercase "
        f"({casing_rule}), casual tone/slang ({top_words}), and occasional emojis ({top_emojis}).\n"
        "Use the retrieved historical exchanges ONLY as tone and phrasing inspiration. "
        "Strictly NEVER repeat names, places, organizations, or specific unrelated events "
        "from the retrieved snippets. Output only the reply text with no speaker label."
    )


def _build_user_prompt(
    user_message: str,
    retrieved: list[tuple[ExchangePair, float]],
) -> str:
    """Format the top-3 retrieved style snippets and latest user message."""
    snippet_lines: list[str] = []
    for idx, (pair, _score) in enumerate(retrieved[:3], start=1):
        q_clip = re.sub(r"\s+", " ", pair.query).strip()[:160]
        r_clip = re.sub(r"\s+", " ", pair.reply).strip()[:160]
        snippet_lines.append(f"{idx}. You: {q_clip}\n   Her: {r_clip}")

    snippets_block = "\n".join(snippet_lines) if snippet_lines else "(no matching snippets)"
    return (
        "Retrieved style reference exchanges (tone/slang only, do NOT copy facts/names):\n"
        f"{snippets_block}\n\n"
        f"Latest message from You: {user_message}\n"
        "Reply as Her:"
    )


# --- Standard-Library LLM Generation ---


def _post_json(
    url: str,
    payload: dict[str, object],
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> dict[str, object]:
    """Send an HTTP POST JSON request using urllib.request and decode JSON."""
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)

    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def _clean_generated_reply(text: str) -> str:
    """Strip accidental speaker prefixes, outer quotes, and excess whitespace."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(r"^(?:her|reply)\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _call_gemini(system_prompt: str, user_prompt: str, api_key: str) -> str:
    """Generate a reply via the Gemini REST API using GEMINI_API_KEY."""
    full_prompt = f"{system_prompt}\n\n{user_prompt}"
    payload: dict[str, object] = {
        "contents": [{"parts": [{"text": full_prompt}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 120},
    }
    data = _post_json(
        GEMINI_URL,
        payload,
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
    )
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Gemini response contained no candidates.")

    content = candidates[0].get("content", {})
    parts = content.get("parts", [])
    texts = [
        str(part.get("text", ""))
        for part in parts
        if isinstance(part, dict) and part.get("text") and not part.get("thought")
    ]
    reply = _clean_generated_reply(" ".join(texts))
    if not reply:
        raise ValueError("Gemini response contained empty text.")
    return reply


def _call_ollama(system_prompt: str, user_prompt: str) -> str:
    """Generate a reply via a local Ollama server at localhost:11434."""
    model = os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL
    payload: dict[str, object] = {
        "model": model,
        "system": system_prompt,
        "prompt": user_prompt,
        "stream": False,
        "options": {"temperature": 0.7, "num_predict": 120},
    }
    data = _post_json(OLLAMA_URL, payload)
    reply = _clean_generated_reply(str(data.get("response", "")))
    if not reply:
        raise ValueError("Ollama response was empty.")
    return reply


def generate_reply(
    user_message: str,
    retriever: ChatRetriever,
    profile: StyleProfile,
) -> str:
    """Retrieve top-3 historical exchanges and generate a style-matched reply."""
    retrieved = retriever.retrieve(user_message, top_k=3)
    system_prompt = _build_system_prompt(profile)
    user_prompt = _build_user_prompt(user_message, retrieved)

    use_ollama = os.environ.get("USE_OLLAMA", "").strip() == "1"
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    try:
        if use_ollama:
            return _call_ollama(system_prompt, user_prompt)
        if api_key:
            return _call_gemini(system_prompt, user_prompt, api_key)
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="ignore")
        print(f"[Generation HTTP {e.code} error: {error_body}; falling back to retrieval]", file=sys.stderr)
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
        print(f"[Generation warning: {exc}; falling back to retrieval]", file=sys.stderr)

    return retriever.respond(user_message, top_k=3)


# --- Startup Summary & Interactive Loop ---


def _print_startup_summary(parsed: ParsedChat, retriever: ChatRetriever) -> None:
    """Display parsing, indexing, generation backend, and 'Her' style metrics."""
    profile = parsed.her_profile
    top_words = (
        ", ".join(f"{word} ({count})" for word, count in profile.top_words[:6])
        or "none"
    )
    top_emojis = (
        " ".join(f"{emoji}({count})" for emoji, count in profile.top_emojis[:5])
        or "none"
    )

    print("=" * 60)
    print("WhatsApp RAG Chatbot Ready (TF-IDF Retrieval + LLM Generation)")
    print("=" * 60)
    print(f"Total turns parsed : {len(parsed.turns)}")
    print(f"Pairs indexed      : {retriever.pair_count}")
    print(f"Vocabulary size    : {retriever.vocab_size}")
    print(f"Generator backend  : {_active_backend_label()}")
    print("-" * 60)
    print("Her Style Profile:")
    print(f"  Avg length       : {profile.avg_chars:.1f} chars / {profile.avg_words:.1f} words")
    print(f"  Lowercase ratio  : {profile.lowercase_ratio * 100:.1f}%")
    print(f"  Top words/slang  : {top_words}")
    print(f"  Top emojis       : {top_emojis}")
    print("=" * 60)
    print("Type your message below. Enter 'exit' or 'quit' to stop.\n")


def main() -> None:
    """Load chat.txt, build the TF-IDF index, and run the chat loop."""
    _configure_console_utf8()

    chat_path = Path(__file__).resolve().parent / "chat.txt"
    if not chat_path.is_file():
        chat_path = Path("chat.txt")

    parsed = parse_chat(chat_path)
    retriever = ChatRetriever(parsed.pairs, her_profile=parsed.her_profile)
    _print_startup_summary(parsed, retriever)

    if retriever.pair_count == 0:
        print("No (You -> Her) exchange pairs found in chat.txt.")
        return

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break

        if not user_input:
            continue
        if user_input.lower() in EXIT_COMMANDS:
            print("Exiting chat.")
            break

        reply = generate_reply(user_input, retriever, parsed.her_profile)
        print(f"Her: {reply}")


if __name__ == "__main__":
    main()
