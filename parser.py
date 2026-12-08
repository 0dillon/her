"""WhatsApp chat parser and linguistic style analyzer (standard library only)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable


# --- Compiled Regex Patterns ---

# Invisible directional / BOM characters often embedded in WhatsApp exports.
INVISIBLE_CHARS_RE = re.compile(r"[\ufeff\u200e\u200f\u202a-\u202e]")

# Matches both WhatsApp export timestamp prefixes:
#   1) 12/05/2026, 10:42 - Sender: Message
#   2) [12/05/2026, 10:42:15] Sender: Message  (also supports 12h AM/PM)
TIMESTAMP_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"\[\s*\d{1,4}[/-]\d{1,2}[/-]\d{2,4},?\s+\d{1,2}:\d{2}(?::\d{2})?(?:[\s\u202f\u00a0]*[APMapm]{2})?\s*\]"
    r"|"
    r"\d{1,4}[/-]\d{1,2}[/-]\d{2,4},?\s+\d{1,2}:\d{2}(?::\d{2})?(?:[\s\u202f\u00a0]*[APMapm]{2})?\s*-\s*"
    r")\s*(.*)$"
)

SENDER_BODY_RE = re.compile(r"^([^:\n]{1,80}?):(?:\s+(.*)|)$")

# Omitted media placeholders across WhatsApp platforms.
OMITTED_MEDIA_RE = re.compile(
    r"<[^>\n]*\bomitted\b[^>]*>"
    r"|\b(?:media|image|video|audio|voice message|sticker|document|gif)\s+omitted\b",
    re.IGNORECASE,
)

# Encryption and deleted-message system notices.
SYSTEM_NOTICE_RE = re.compile(
    r"messages and calls are end-to-end encrypted"
    r"|your security code with .* changed"
    r"|this message was deleted"
    r"|you deleted this message"
    r"|waiting for this message"
    r"|changed the subject"
    r"|changed this group",
    re.IGNORECASE,
)

# URLs, email addresses, and candidate phone numbers.
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.IGNORECASE)
PHONE_CANDIDATE_RE = re.compile(
    r"(?:(?:\+|00)\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{2,4}"
)

WORD_RE = re.compile(r"[a-zA-Z0-9']+")

STOP_WORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "if", "then", "else", "when",
        "is", "am", "are", "was", "were", "be", "been", "being", "have",
        "has", "had", "do", "does", "did", "will", "would", "can", "could",
        "should", "may", "might", "must", "to", "of", "in", "for", "on",
        "with", "at", "by", "from", "as", "into", "about", "like", "that",
        "this", "these", "those", "it", "its", "it's", "i", "i'm", "ive",
        "you", "your", "you're", "me", "my", "we", "our", "they", "their",
        "them", "he", "she", "his", "her", "so", "just", "not", "no", "yes",
        "yeah", "ok", "okay", "oh", "lol", "too", "very", "more", "what",
        "why", "how", "who", "where", "all", "out", "up", "get", "got",
        "go", "going", "know", "see", "one", "don't", "dont", "didn't",
    }
)


# --- Data Models ---


@dataclass(frozen=True)
class Turn:
    """A single merged conversational turn from either 'You' or 'Her'."""

    sender: str
    text: str


@dataclass(frozen=True)
class ExchangePair:
    """A historical (You -> Her) conversational exchange."""

    query: str
    reply: str


@dataclass(frozen=True)
class StyleProfile:
    """Linguistic style summary extracted from 'Her' turns."""

    total_her_turns: int
    avg_chars: float
    avg_words: float
    lowercase_ratio: float
    top_words: list[tuple[str, int]]
    top_emojis: list[tuple[str, int]]


@dataclass(frozen=True)
class ParsedChat:
    """Container for parsed turns, indexed exchange pairs, and style metrics."""

    turns: list[Turn]
    pairs: list[ExchangePair]
    her_profile: StyleProfile


# --- Cleaning & Extraction Helpers ---


def _strip_phone_numbers(text: str) -> str:
    """Remove phone-like sequences containing 7 or more digits."""

    def _replace_if_phone(match: re.Match[str]) -> str:
        token = match.group(0)
        digit_count = sum(1 for ch in token if ch.isdigit())
        return " " if digit_count >= 7 else token

    return PHONE_CANDIDATE_RE.sub(_replace_if_phone, text)


def _clean_text(raw_text: str) -> str:
    """Strip media tags, system notices, URLs, emails, and phone numbers."""
    text = INVISIBLE_CHARS_RE.sub("", raw_text)
    if SYSTEM_NOTICE_RE.search(text):
        # Drop lines that are purely system/deleted notices.
        kept_lines = [
            line for line in text.splitlines() if not SYSTEM_NOTICE_RE.search(line)
        ]
        text = "\n".join(kept_lines)

    text = OMITTED_MEDIA_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = _strip_phone_numbers(text)

    # Normalize spacing while preserving single spaces between words.
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n+", " ", text)
    return text.strip()


def _is_emoji_char(ch: str) -> bool:
    """Return True if a Unicode character falls in common emoji blocks."""
    cp = ord(ch)
    return (
        0x1F300 <= cp <= 0x1FAFF
        or 0x2600 <= cp <= 0x27BF
        or 0x2300 <= cp <= 0x23FF
        or 0x1F1E6 <= cp <= 0x1F1FF
    )


def _extract_emojis(text: str) -> list[str]:
    """Extract emoji characters from text, ignoring variation selectors."""
    return [ch for ch in text if _is_emoji_char(ch)]


# --- Parsing Pipeline ---


def _read_raw_messages(filepath: Path) -> list[tuple[str, str]]:
    """Read chat.txt and group multi-line WhatsApp messages with raw senders."""
    raw_messages: list[tuple[str, str]] = []
    current_sender: str | None = None
    current_lines: list[str] = []

    def _flush_current() -> None:
        nonlocal current_sender, current_lines
        if current_sender is not None and current_lines:
            cleaned = _clean_text("\n".join(current_lines))
            if cleaned:
                raw_messages.append((current_sender, cleaned))
        current_sender = None
        current_lines = []

    with filepath.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = INVISIBLE_CHARS_RE.sub("", raw_line).rstrip("\r\n")
            ts_match = TIMESTAMP_PREFIX_RE.match(line)
            if ts_match:
                _flush_current()
                remainder = ts_match.group(1).strip()
                sender_match = SENDER_BODY_RE.match(remainder)
                if sender_match:
                    candidate_sender = sender_match.group(1).strip()
                    body = (sender_match.group(2) or "").strip()
                    if candidate_sender and not SYSTEM_NOTICE_RE.search(remainder):
                        current_sender = candidate_sender
                        current_lines = [body] if body else []
                continue

            if SYSTEM_NOTICE_RE.search(line):
                continue

            if current_sender is not None:
                current_lines.append(line)

    _flush_current()
    return raw_messages


def _remap_senders(raw_messages: list[tuple[str, str]]) -> list[Turn]:
    """Detect the top two senders and anonymize them into 'You' and 'Her'."""
    if not raw_messages:
        return []

    counts = Counter(sender for sender, _ in raw_messages)
    top_two = [sender for sender, _ in counts.most_common(2)]
    if len(top_two) < 2:
        sole = top_two[0]
        role = "You" if sole.lower() == "you" else "Her"
        turns = [Turn(sender=role, text=text) for _, text in raw_messages]
        raw_messages.clear()
        counts.clear()
        return turns

    first, second = top_two
    if first.lower() == "you":
        sender_map = {first: "You", second: "Her"}
    elif second.lower() == "you":
        sender_map = {second: "You", first: "Her"}
    else:
        sender_map = {first: "You", second: "Her"}

    anonymized: list[Turn] = []
    for raw_sender, text in raw_messages:
        role = sender_map.get(raw_sender)
        if role is not None:
            anonymized.append(Turn(sender=role, text=text))

    # Purge raw sender references immediately so no real names persist in memory.
    raw_messages.clear()
    counts.clear()
    sender_map.clear()
    return anonymized


def _merge_bursts(messages: Iterable[Turn]) -> list[Turn]:
    """Merge consecutive messages from the same sender into single turns."""
    merged: list[Turn] = []
    for msg in messages:
        if merged and merged[-1].sender == msg.sender:
            combined = f"{merged[-1].text} {msg.text}".strip()
            merged[-1] = Turn(sender=msg.sender, text=combined)
        else:
            merged.append(msg)
    return merged


def _build_pairs(turns: list[Turn]) -> list[ExchangePair]:
    """Build adjacent (You -> Her) conversational exchange pairs."""
    pairs: list[ExchangePair] = []
    for idx in range(len(turns) - 1):
        if turns[idx].sender == "You" and turns[idx + 1].sender == "Her":
            pairs.append(ExchangePair(query=turns[idx].text, reply=turns[idx + 1].text))
    return pairs


def _build_style_profile(turns: list[Turn]) -> StyleProfile:
    """Compute linguistic metrics for 'Her' across all merged turns."""
    her_texts = [turn.text for turn in turns if turn.sender == "Her"]
    if not her_texts:
        return StyleProfile(
            total_her_turns=0,
            avg_chars=0.0,
            avg_words=0.0,
            lowercase_ratio=0.0,
            top_words=[],
            top_emojis=[],
        )

    total_chars = sum(len(text) for text in her_texts)
    word_counts_per_msg = [len(WORD_RE.findall(text)) for text in her_texts]
    total_words = sum(word_counts_per_msg)

    alpha_turns = [text for text in her_texts if any(ch.isalpha() for ch in text)]
    lowercase_turns = sum(1 for text in alpha_turns if text == text.lower())
    lowercase_ratio = lowercase_turns / len(alpha_turns) if alpha_turns else 0.0

    word_freq: Counter[str] = Counter()
    emoji_freq: Counter[str] = Counter()
    for text in her_texts:
        for token in WORD_RE.findall(text.lower()):
            cleaned = token.strip("'")
            if len(cleaned) >= 2 and cleaned not in STOP_WORDS and not cleaned.isdigit():
                word_freq[cleaned] += 1
        for emoji in _extract_emojis(text):
            emoji_freq[emoji] += 1

    return StyleProfile(
        total_her_turns=len(her_texts),
        avg_chars=total_chars / len(her_texts),
        avg_words=total_words / len(her_texts),
        lowercase_ratio=lowercase_ratio,
        top_words=word_freq.most_common(10),
        top_emojis=emoji_freq.most_common(5),
    )


def parse_chat(filepath: str | Path = "chat.txt") -> ParsedChat:
    """Parse a WhatsApp export file into turns, (You -> Her) pairs, and style."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Chat file not found: {path}")

    raw_messages = _read_raw_messages(path)
    anonymized = _remap_senders(raw_messages)
    turns = _merge_bursts(anonymized)
    pairs = _build_pairs(turns)
    her_profile = _build_style_profile(turns)
    return ParsedChat(turns=turns, pairs=pairs, her_profile=her_profile)
