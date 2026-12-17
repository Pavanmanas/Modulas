"""Deterministic hybrid lexical, TF-IDF cosine, and metric similarity utilities."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "from",
        "by",
        "is",
        "are",
        "was",
        "were",
        "be",
        "this",
        "that",
        "info",
        "warn",
        "warning",
        "error",
        "err",
        "ts",
        "msg",
        "level",
        "svc",
        "host",
        "pod",
    }
)

_LOG_PATTERN_RE = re.compile(
    r"(?:"
    r"[A-Z][A-Z0-9_]{2,}"  # UPPER_SNAKE error codes e.g. POOL_EXHAUSTED, HTTP_503
    r"|[A-Za-z]+(?:Error|Exception|Timeout|Failure|Exhausted|Rejected|Lag)"  # Exception names
    r"|status=\d{3}"  # HTTP status codes
    r"|err=[a-zA-Z0-9_:-]+"
    r")",
)

_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def normalize_tokens(text: str) -> list[str]:
    """Tokenize text while splitting snake_case, kebab-case, and CamelCase identifiers."""
    expanded = _CAMEL_SPLIT_RE.sub(" ", text)
    raw_tokens = _TOKEN_RE.findall(expanded.lower())
    return [tok for tok in raw_tokens if len(tok) > 1 and tok not in _STOPWORDS]


_TIMESTAMP_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z?\b")
_CONTAINS_DIGIT_ONLY_OR_TIME_RE = re.compile(r"^\d+[a-z]*\d*$")


def extract_log_patterns(logs: Iterable[str]) -> set[str]:
    """Extract canonical error codes, exception names, and status markers from log lines."""
    patterns: set[str] = set()
    for raw_line in logs:
        line = _TIMESTAMP_RE.sub("", raw_line)
        for match in _LOG_PATTERN_RE.findall(line):
            patterns.add(match.lower())
        # Also include normalized non-numeric tokens for lines carrying ERROR/WARN/CRITICAL
        upper = line.upper()
        if any(lvl in upper for lvl in ("ERROR", "WARN", "CRITICAL", "FATAL", "TIMEOUT", "FAIL")):
            for tok in normalize_tokens(line):
                if not _CONTAINS_DIGIT_ONLY_OR_TIME_RE.match(tok):
                    patterns.add(tok)
    return patterns


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    """Compute Jaccard similarity between two token/pattern sets in [0.0, 1.0]."""
    if not a and not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def service_similarity(svc_a: str, svc_b: str) -> float:
    """Compute normalized service name similarity in [0.0, 1.0]."""
    a_clean = svc_a.strip().lower()
    b_clean = svc_b.strip().lower()
    if a_clean == b_clean:
        return 1.0
    toks_a = set(normalize_tokens(a_clean))
    toks_b = set(normalize_tokens(b_clean))
    return jaccard_similarity(toks_a, toks_b)


def metric_similarity(metrics_a: dict[str, float], metrics_b: dict[str, float]) -> float:
    """Compute structured numeric metric similarity in [0.0, 1.0].

    Uses scale-invariant relative proximity across overlapping metric keys,
    scaled by metric schema overlap so shared operational dimensions match closely.
    """
    if not metrics_a or not metrics_b:
        return 0.0
    keys_a = set(metrics_a.keys())
    keys_b = set(metrics_b.keys())
    shared = keys_a & keys_b
    if not shared:
        return 0.0
    union = keys_a | keys_b

    per_key_sims: list[float] = []
    for key in shared:
        va = float(metrics_a[key])
        vb = float(metrics_b[key])
        if va == vb:
            per_key_sims.append(1.0)
            continue
        denom = max(abs(va), abs(vb), 1e-6)
        rel_diff = min(1.0, abs(va - vb) / denom)
        per_key_sims.append(1.0 - rel_diff)

    mean_sim = sum(per_key_sims) / len(per_key_sims)
    schema_coverage = len(shared) / len(union)
    return max(0.0, min(1.0, mean_sim * (0.5 + 0.5 * schema_coverage)))


class TfidfCorpusScorer:
    """Lightweight deterministic TF-IDF cosine scorer over incident signatures and logs."""

    def __init__(self, documents: list[list[str]]) -> None:
        self._num_docs = len(documents)
        self._df: Counter[str] = Counter()
        for doc in documents:
            self._df.update(set(doc))

    def _tfidf_vector(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        tf = Counter(tokens)
        total = len(tokens)
        vec: dict[str, float] = {}
        n_docs = max(self._num_docs, 1)
        for term, count in tf.items():
            df = self._df.get(term, 0)
            # Smooth IDF so unseen query terms still contribute smoothly
            idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
            vec[term] = (count / total) * idf
        return vec

    def cosine_similarity(self, tokens_a: list[str], tokens_b: list[str]) -> float:
        """Compute cosine similarity between two token lists in [0.0, 1.0]."""
        va = self._tfidf_vector(tokens_a)
        vb = self._tfidf_vector(tokens_b)
        if not va or not vb:
            return 0.0

        dot = sum(val * vb[k] for k, val in va.items() if k in vb)
        if dot <= 0.0:
            return 0.0
        norm_a = math.sqrt(sum(v * v for v in va.values()))
        norm_b = math.sqrt(sum(v * v for v in vb.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def build_incident_tokens(service: str, alert_signature: str, logs: Iterable[str]) -> list[str]:
    """Build weighted token representation of an alert or incident."""
    tokens: list[str] = []
    # Up-weight service and signature tokens slightly via repetition (tf signal)
    svc_toks = normalize_tokens(service)
    sig_toks = normalize_tokens(alert_signature)
    tokens.extend(svc_toks * 2)
    tokens.extend(sig_toks * 3)
    for line in logs:
        tokens.extend(normalize_tokens(line))
    return tokens


def compute_hybrid_similarity(
    *,
    query_service: str,
    query_signature: str,
    query_logs: list[str],
    doc_service: str,
    doc_signature: str,
    doc_logs: list[str],
    scorer: TfidfCorpusScorer,
) -> float:
    """Compute hybrid lexical + TF-IDF cosine similarity in [0.0, 1.0].

    Combines:
      - 0.50 * TF-IDF cosine over service + signature + logs
      - 0.25 * service name similarity
      - 0.25 * log error-pattern + signature lexical Jaccard
    """
    q_tokens = build_incident_tokens(query_service, query_signature, query_logs)
    d_tokens = build_incident_tokens(doc_service, doc_signature, doc_logs)

    tfidf_sim = scorer.cosine_similarity(q_tokens, d_tokens)
    svc_sim = service_similarity(query_service, doc_service)

    q_patterns = extract_log_patterns(query_logs) | set(normalize_tokens(query_signature))
    d_patterns = extract_log_patterns(doc_logs) | set(normalize_tokens(doc_signature))
    pattern_sim = jaccard_similarity(q_patterns, d_patterns)

    combined = (0.50 * tfidf_sim) + (0.25 * svc_sim) + (0.25 * pattern_sim)
    return max(0.0, min(1.0, round(combined, 6)))
