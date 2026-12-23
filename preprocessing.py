"""
preprocessing.py
----------------
Beginner-friendly Natural Language Processing (NLP) text cleaning functions
for the SMS Spam Detection system.

Why preprocess text?
Raw text messages contain capital letters, punctuation, URLs, numbers, and
common filler words ("the", "is", "and") that add noise. Cleaning the text
helps the TF-IDF vectorizer and Multinomial Naive Bayes model focus on the
most meaningful words.
"""

import html
import re
from typing import Dict, List

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# We use scikit-learn's built-in list of English stopwords so beginners don't
# need to download extra NLTK corpora.
# We keep a few words that carry useful meaning in SMS spam detection:
#   - "call" and "now" (very common in spam like "Call now to claim!")
#   - "no" and "not" (useful for negations in normal messages)
KEEP_WORDS = {"call", "now", "no", "not"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - KEEP_WORDS

# Pre-compiled regular expressions for fast, readable text cleaning
URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", flags=re.IGNORECASE)
CURRENCY_PATTERN = re.compile(r"[£$€₹]")
NUMBER_PATTERN = re.compile(r"\b\d+\b")
NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
MULTI_SPACE_PATTERN = re.compile(r"\s+")


def clean_text_with_steps(text: str) -> Dict[str, object]:
    """
    Clean a single SMS message and return both the final cleaned string and
    intermediate steps (useful for explaining NLP in the Streamlit UI).

    Args:
        text: The raw message text entered by the user or loaded from dataset.

    Returns:
        A dictionary containing:
          - original: Original input text
          - lowercase: Text converted to lowercase
          - normalized: URLs, emails, currency symbols, and numbers standardized
          - tokens: List of remaining meaningful words
          - cleaned: Final space-joined cleaned text string
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    original = text.strip()

    # Step 1: Decode HTML entities (e.g. "&lt;#&gt;" -> "<#>") and lowercase
    # so "FREE" and "free" match the same word.
    lower_text = html.unescape(original).lower()

    # Step 2: Replace URLs, emails, currency symbols, and standalone numbers
    # with simple marker words instead of deleting them completely. This lets
    # the model learn that messages with links, money symbols, or numbers are
    # more common in spam.
    normalized = URL_PATTERN.sub(" urltoken ", lower_text)
    normalized = EMAIL_PATTERN.sub(" emailtoken ", normalized)
    normalized = CURRENCY_PATTERN.sub(" moneytoken ", normalized)
    normalized = NUMBER_PATTERN.sub(" numbertoken ", normalized)

    # Step 3: Remove punctuation and any remaining non-letter characters
    letters_only = NON_ALPHA_PATTERN.sub(" ", normalized)
    letters_only = MULTI_SPACE_PATTERN.sub(" ", letters_only).strip()

    # Step 4: Tokenize (split into words) and remove stopwords & 1-letter noise
    tokens: List[str] = [
        word
        for word in letters_only.split()
        if word not in STOP_WORDS and len(word) > 1
    ]

    # Step 5: Join the cleaned tokens back into a single string for TF-IDF
    cleaned = " ".join(tokens)

    return {
        "original": original,
        "lowercase": lower_text,
        "normalized": MULTI_SPACE_PATTERN.sub(" ", normalized).strip(),
        "tokens": tokens,
        "cleaned": cleaned,
    }


def clean_text(text: str) -> str:
    """
    Convenience function that returns only the final cleaned message string.
    """
    return str(clean_text_with_steps(text)["cleaned"])
