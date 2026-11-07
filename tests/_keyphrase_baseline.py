"""The keyphrase functions as they were before a run shared one corpus index.

``top_keyphrases_tfidf`` and ``extract_simple_keywords`` tokenised every text on every
call and counted a corpus's document frequencies with a nested loop. The copies below
are those bodies, kept so a test can compare what the functions return now, with or
without an index, against what they returned then. They call the module's own
``_tokenize``, ``_strip_role_markers`` and ``_build_ngrams`` by attribute (the tokenising
itself did not change), so a change to the tokenising moves both sides together and a
test that spies on ``_tokenize`` sees the reference's calls too.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from engrava.domain.enums import (
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtType,
    ThoughtVisibility,
)
from engrava.domain.models.thought import ThoughtRecord
from engrava.extensions import dreaming_keyphrases as keyphrases

if TYPE_CHECKING:
    from collections.abc import Sequence


def thought(content: str, thought_id: str = "t-x") -> ThoughtRecord:
    """Build a ``ThoughtRecord`` that carries ``content``."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence="essence",
        content=content,
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.CREATED,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        confidence=0.9,
        source_type=KnowledgeSource.EXPERIENCE,
        visibility=ThoughtVisibility.SELECTIVE,
    )


def baseline_extract_simple_keywords(texts: Sequence[str], *, top_n: int = 10) -> list[str]:
    """``extract_simple_keywords`` before the index."""
    freq: dict[str, int] = {}
    for text in texts:
        for token in keyphrases._tokenize(keyphrases._strip_role_markers(text)):
            freq[token] = freq.get(token, 0) + 1
    sorted_words = sorted(freq, key=lambda w: freq[w], reverse=True)
    return sorted_words[:top_n]


def baseline_top_keyphrases_tfidf(
    cluster: Sequence[ThoughtRecord], *, corpus: Sequence[str], top_n: int = 3
) -> list[dict[str, float | str]]:
    """``top_keyphrases_tfidf`` before the index."""
    cluster_tokens_per_member = [
        keyphrases._tokenize(keyphrases._strip_role_markers(member.content)) for member in cluster
    ]
    cluster_phrases: list[str] = []
    for tokens in cluster_tokens_per_member:
        cluster_phrases.extend(keyphrases._build_ngrams(tokens, n=2))
        cluster_phrases.extend(keyphrases._build_ngrams(tokens, n=3))
    if not cluster_phrases:
        return []

    tf_counts: dict[str, int] = {}
    for phrase in cluster_phrases:
        tf_counts[phrase] = tf_counts.get(phrase, 0) + 1
    unique_phrases = sorted(tf_counts.keys())

    corpus_token_lists = [
        keyphrases._tokenize(keyphrases._strip_role_markers(doc)) for doc in corpus
    ]
    corpus_phrase_sets: list[set[str]] = []
    for tokens in corpus_token_lists:
        bigrams = set(keyphrases._build_ngrams(tokens, n=2))
        trigrams = set(keyphrases._build_ngrams(tokens, n=3))
        corpus_phrase_sets.append(bigrams | trigrams)

    n_docs = len(corpus_phrase_sets)
    df_counts: dict[str, int] = dict.fromkeys(unique_phrases, 0)
    for doc_phrases in corpus_phrase_sets:
        for phrase in unique_phrases:
            if phrase in doc_phrases:
                df_counts[phrase] += 1

    tf_array = np.array([tf_counts[p] for p in unique_phrases], dtype=np.float64)
    df_array = np.array([df_counts[p] for p in unique_phrases], dtype=np.float64)
    idf_array = np.log((1.0 + n_docs) / (1.0 + df_array))
    score_array = tf_array * idf_array

    indexed = sorted(
        enumerate(unique_phrases),
        key=lambda pair: (-score_array[pair[0]], pair[1]),
    )
    return [
        {"phrase": phrase, "score": round(float(score_array[idx]), 4)}
        for idx, phrase in indexed[:top_n]
    ]
