"""Module 2: NLP Text Processing using NLTK, spaCy, and scikit-learn TF-IDF."""

from __future__ import annotations

import html
import re
import string
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

try:
    import spacy
except ImportError:  # pragma: no cover
    spacy = None

# Preserve negation and intent-critical words when removing stopwords
NEGATION_WORDS = {
    "no",
    "not",
    "nor",
    "never",
    "none",
    "nothing",
    "nowhere",
    "neither",
    "cannot",
    "can't",
    "won't",
    "don't",
    "didn't",
    "doesn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "hasn't",
    "haven't",
    "hadn't",
    "shouldn't",
    "wouldn't",
    "couldn't",
}

CONTRACTIONS: Dict[str, str] = {
    "can't": "can not",
    "won't": "will not",
    "don't": "do not",
    "didn't": "did not",
    "doesn't": "does not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "hasn't": "has not",
    "haven't": "have not",
    "hadn't": "had not",
    "shouldn't": "should not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "i'm": "i am",
    "i've": "i have",
    "i'll": "i will",
    "i'd": "i would",
    "you're": "you are",
    "it's": "it is",
    "that's": "that is",
    "what's": "what is",
    "where's": "where is",
}


def ensure_nltk_resources() -> None:
    """Download required NLTK corpora quietly if missing."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(name, quiet=True)
            except Exception:
                pass


@dataclass
class ProcessedText:
    """Structured NLP output for a customer query or document snippet."""

    original_text: str
    cleaned_text: str
    sentences: List[str] = field(default_factory=list)
    tokens: List[str] = field(default_factory=list)
    normalized_tokens: List[str] = field(default_factory=list)
    normalized_text: str = ""
    keywords: List[str] = field(default_factory=list)
    entities: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_text": self.original_text,
            "cleaned_text": self.cleaned_text,
            "sentences": self.sentences,
            "tokens": self.tokens,
            "normalized_tokens": self.normalized_tokens,
            "normalized_text": self.normalized_text,
            "keywords": self.keywords,
            "entities": self.entities,
        }


class TextPreprocessor:
    """Production-style NLP preprocessing pipeline combining NLTK and spaCy."""

    def __init__(self, use_spacy: bool = True) -> None:
        ensure_nltk_resources()
        try:
            base_stops = set(stopwords.words("english"))
        except LookupError:
            base_stops = {
                "a",
                "an",
                "the",
                "is",
                "are",
                "was",
                "were",
                "in",
                "on",
                "at",
                "to",
                "for",
                "of",
                "and",
                "or",
                "with",
                "this",
                "that",
            }
        self.stop_words = base_stops - NEGATION_WORDS
        self.lemmatizer = WordNetLemmatizer()
        self.nlp = None
        if use_spacy and spacy is not None:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except Exception:
                self.nlp = None

    def clean_text(self, text: str) -> str:
        """Clean raw user input, decode HTML, remove URLs/noise, expand contractions."""
        if not text:
            return ""
        cleaned = html.unescape(text)
        # Remove HTML tags
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        # Replace URLs and email addresses with space
        cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
        # Lowercase for consistent normalization
        cleaned = cleaned.lower()
        # Expand common contractions before stripping punctuation
        for contraction, expanded in CONTRACTIONS.items():
            cleaned = re.sub(rf"\b{re.escape(contraction)}\b", expanded, cleaned)
        # Keep alphanumeric, spaces, and basic sentence punctuation
        cleaned = re.sub(r"[^a-z0-9\s\.\?\!#\-]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def split_sentences(self, text: str) -> List[str]:
        """Tokenize text into sentences using NLTK with regex fallback."""
        if not text.strip():
            return []
        try:
            sentences = sent_tokenize(text.strip())
            return [s.strip() for s in sentences if s.strip()]
        except Exception:
            parts = re.split(r"(?<=[.!?])\s+", text.strip())
            return [p.strip() for p in parts if p.strip()]

    def tokenize_and_normalize(self, cleaned_text: str) -> tuple[List[str], List[str], List[str], List[Dict[str, str]]]:
        """Tokenize, lemmatize, remove stopwords, and extract keywords & entities."""
        if not cleaned_text:
            return [], [], [], []

        entities: List[Dict[str, str]] = []
        keywords: List[str] = []

        if self.nlp is not None:
            doc = self.nlp(cleaned_text)
            tokens = [t.text for t in doc if not t.is_space]
            normalized_tokens: List[str] = []
            for token in doc:
                if token.is_space or token.is_punct:
                    continue
                lemma = token.lemma_.lower().strip()
                if not lemma or lemma in string.punctuation:
                    continue
                if lemma in self.stop_words and lemma not in NEGATION_WORDS:
                    continue
                normalized_tokens.append(lemma)
                if token.pos_ in {"NOUN", "PROPN", "VERB", "ADJ"} and len(lemma) > 2:
                    if lemma not in keywords:
                        keywords.append(lemma)
            entities = [{"text": ent.text, "label": ent.label_} for ent in doc.ents]
            return tokens, normalized_tokens, keywords[:10], entities

        # NLTK fallback path
        try:
            raw_tokens = word_tokenize(cleaned_text)
        except Exception:
            raw_tokens = re.findall(r"[a-z0-9#\-]+", cleaned_text)

        tokens = [t for t in raw_tokens if t.strip()]
        normalized_tokens = []
        for tok in tokens:
            if tok in string.punctuation:
                continue
            try:
                lemma = self.lemmatizer.lemmatize(tok)
            except Exception:
                lemma = tok
            if lemma in self.stop_words and lemma not in NEGATION_WORDS:
                continue
            normalized_tokens.append(lemma)
            if len(lemma) > 2 and lemma.isalpha() and lemma not in keywords:
                keywords.append(lemma)

        return tokens, normalized_tokens, keywords[:10], entities

    def process(self, text: str) -> ProcessedText:
        """Run full NLP preprocessing pipeline on input text."""
        sentences = self.split_sentences(text)
        cleaned = self.clean_text(text)
        tokens, norm_tokens, keywords, entities = self.tokenize_and_normalize(cleaned)
        return ProcessedText(
            original_text=text,
            cleaned_text=cleaned,
            sentences=sentences,
            tokens=tokens,
            normalized_tokens=norm_tokens,
            normalized_text=" ".join(norm_tokens) if norm_tokens else cleaned,
            keywords=keywords,
            entities=entities,
        )

    def normalize_for_vectorizer(self, text: str) -> str:
        """Fast helper returning normalized string suitable for TF-IDF vectorization."""
        return self.process(text).normalized_text


def build_tfidf_vectorizer(max_features: int = 4000) -> FeatureUnion:
    """Create a combined word + character-ngram TF-IDF representation (all non-negative)."""
    return FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=max_features,
                    sublinear_tf=True,
                    min_df=1,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=max_features,
                    sublinear_tf=True,
                    min_df=2,
                ),
            ),
        ]
    )
