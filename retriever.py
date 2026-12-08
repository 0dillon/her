"""Zero-dependency TF-IDF + cosine-similarity retriever for chat exchanges."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import re

from parser import ExchangePair, StyleProfile


TOKEN_RE = re.compile(r"[a-zA-Z0-9']+")


# --- Tokenization & Feature Extraction ---


def _tokenize(text: str) -> list[str]:
    """Tokenize text into normalized unigrams and bigrams for retrieval."""
    words = [
        tok.strip("'")
        for tok in TOKEN_RE.findall(text.lower())
        if tok.strip("'")
    ]
    if not words:
        return []

    features = list(words)
    if len(words) >= 2:
        features.extend(f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
    return features


def _char_trigrams(text: str) -> Counter[str]:
    """Build character 3-gram counts as a fuzzy fallback for unseen wording."""
    collapsed = re.sub(r"\s+", " ", text.lower().strip())
    normalized = f" {collapsed} "
    if len(normalized) < 3:
        return Counter([normalized]) if normalized.strip() else Counter()
    return Counter(normalized[i : i + 3] for i in range(len(normalized) - 2))


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    """Compute cosine similarity between two sparse term-count dictionaries."""
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(val * b[key] for key, val in a.items() if key in b)
    if dot == 0.0:
        return 0.0
    norm_a = math.sqrt(sum(val * val for val in a.values()))
    norm_b = math.sqrt(sum(val * val for val in b.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


# --- TF-IDF Vectorizer & Search Engine ---


class ChatRetriever:
    """In-memory TF-IDF cosine-similarity retriever over (You -> Her) pairs."""

    def __init__(
        self,
        pairs: list[ExchangePair],
        her_profile: StyleProfile | None = None,
    ) -> None:
        self.pairs = list(pairs)
        self.her_profile = her_profile
        self.idf: dict[str, float] = {}
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        self._query_trigrams: list[Counter[str]] = []
        self._last_reply: str | None = None
        self._build_index()

    @property
    def vocab_size(self) -> int:
        """Number of unique unigram/bigram features in the TF-IDF vocabulary."""
        return len(self.idf)

    @property
    def pair_count(self) -> int:
        """Total number of indexed (You -> Her) exchange pairs."""
        return len(self.pairs)

    def _build_index(self) -> None:
        """Compute smooth IDF weights and normalized TF-IDF inverted postings."""
        num_docs = len(self.pairs)
        if num_docs == 0:
            return

        doc_freq: Counter[str] = Counter()
        tokenized_docs: list[list[str]] = []

        for pair in self.pairs:
            tokens = _tokenize(pair.query)
            tokenized_docs.append(tokens)
            self._query_trigrams.append(_char_trigrams(pair.query))
            for term in set(tokens):
                doc_freq[term] += 1

        self.idf = {
            term: math.log((1.0 + num_docs) / (1.0 + df)) + 1.0
            for term, df in doc_freq.items()
        }

        for doc_idx, tokens in enumerate(tokenized_docs):
            if not tokens:
                continue
            tf_counts = Counter(tokens)
            weights: dict[str, float] = {
                term: (1.0 + math.log(count)) * self.idf[term]
                for term, count in tf_counts.items()
            }
            norm = math.sqrt(sum(w * w for w in weights.values()))
            if norm == 0.0:
                continue
            for term, weight in weights.items():
                self.postings[term].append((doc_idx, weight / norm))

    def _vectorize_query(self, query: str) -> dict[str, float]:
        """Convert a user query into an L2-normalized sparse TF-IDF vector."""
        tokens = _tokenize(query)
        if not tokens:
            return {}
        tf_counts = Counter(tokens)
        weights = {
            term: (1.0 + math.log(count)) * self.idf[term]
            for term, count in tf_counts.items()
            if term in self.idf
        }
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm == 0.0:
            return {}
        return {term: weight / norm for term, weight in weights.items()}

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[ExchangePair, float]]:
        """Return up to top_k closest historical (You -> Her) pairs with scores."""
        if not self.pairs or top_k <= 0:
            return []

        q_vec = self._vectorize_query(query)
        scores: dict[int, float] = defaultdict(float)

        for term, q_weight in q_vec.items():
            for doc_idx, doc_weight in self.postings.get(term, ()):
                scores[doc_idx] += q_weight * doc_weight

        if scores:
            ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
            results: list[tuple[ExchangePair, float]] = []
            for doc_idx, score in ranked:
                pair = self.pairs[doc_idx]
                if self._last_reply is not None and pair.reply == self._last_reply:
                    continue
                results.append((pair, score))
                if len(results) >= top_k:
                    break

            if not results and ranked:
                # Only fall back to repeating last_reply if every match shares it.
                results = [(self.pairs[idx], score) for idx, score in ranked[:top_k]]
            return results

        # Soft character-trigram fallback when no query tokens appear in vocabulary.
        q_tri = _char_trigrams(query)
        fuzzy_scores = [
            (idx, _cosine_counter(q_tri, doc_tri))
            for idx, doc_tri in enumerate(self._query_trigrams)
        ]
        fuzzy_scores.sort(key=lambda item: item[1], reverse=True)

        results = []
        for idx, score in fuzzy_scores:
            pair = self.pairs[idx]
            if self._last_reply is not None and pair.reply == self._last_reply:
                continue
            results.append((pair, score))
            if len(results) >= top_k:
                break

        if not results and fuzzy_scores:
            results = [(self.pairs[idx], score) for idx, score in fuzzy_scores[:top_k]]
        return results

    def _style_match_reply(self, reply: str) -> str:
        """Apply light linguistic formatting aligned with Her's style profile."""
        cleaned = re.sub(r"\s+", " ", reply).strip()
        if not cleaned:
            return "..."

        if self.her_profile and self.her_profile.lowercase_ratio >= 0.65:
            # Preserve all-caps emphasis (e.g., 'TF', 'DW'), lowercase standard casing.
            if not cleaned.isupper():
                cleaned = cleaned[0].lower() + cleaned[1:]
        return cleaned

    def respond(self, query: str, top_k: int = 5) -> str:
        """Retrieve top-k matches and return a clean, style-matched reply."""
        candidates = self.retrieve(query, top_k=top_k)
        if not candidates:
            return "..."

        best_pair, best_score = candidates[0]

        # Among near-tied top candidates, prefer replies closer to Her's typical length.
        if self.her_profile and self.her_profile.avg_words > 0 and best_score > 0:
            target_len = self.her_profile.avg_words
            close_candidates = [
                (pair, score)
                for pair, score in candidates
                if score >= best_score * 0.90
            ]
            if len(close_candidates) > 1:
                best_pair = min(
                    close_candidates,
                    key=lambda item: abs(len(item[0].reply.split()) - target_len),
                )[0]

        self._last_reply = best_pair.reply
        return self._style_match_reply(best_pair.reply)
