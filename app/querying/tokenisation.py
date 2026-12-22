import re
import unicodedata


# Same stopword list as the JavaScript implementation.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
    "to", "was", "were", "will", "with", "this", "but", "they", "have",
}


def light_stem(word: str) -> str:
    if len(word) <= 3:
        return word

    word = re.sub(r"(ing|ed|ly|es|s)$", "", word)
    return re.sub(r"(ation|tion)$", "te", word)


def tokenize_for_bm25(
    text: str,
    remove_stopwords: bool = True,
    stem: bool = True,
) -> list[str]:
    if not text or not isinstance(text, str):
        return []

    # Decompose accented letters, then remove the same accent range as JS.
    normalized = unicodedata.normalize("NFD", text.lower())
    normalized = re.sub(r"[\u0300-\u036f]", "", normalized)

    # Match JavaScript's Unicode letter/number categories (\p{L} and \p{N}).
    normalized = "".join(
        char if unicodedata.category(char)[0] in {"L", "N"} else " "
        for char in normalized
    )
    tokens = normalized.split()

    if remove_stopwords:
        tokens = [token for token in tokens if token not in STOPWORDS]

    if stem:
        tokens = [light_stem(token) for token in tokens]

    return tokens
