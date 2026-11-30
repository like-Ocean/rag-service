import re
import unicodedata

INPUT_PROFANITY_MESSAGE = "Переформулируйте вопрос без ненормативной лексики."
UNSAFE_OUTPUT_FALLBACK = "Ответ скрыт фильтром безопасности. Сформулируйте нейтральный учебный вопрос."
REDACTED_PROFANITY_MARKER = "[СКРЫТАЯ ЛЕКСИКА]"
MASKED_SOURCE_FRAGMENT = "Фрагмент скрыт системой модерации."
MASKED_DOCUMENT_TITLE = "Название скрыто системой модерации."

_VISUAL_CONFUSABLES = str.maketrans(
    {
        "a": "а",
        "c": "с",
        "e": "е",
        "i": "и",
        "k": "к",
        "m": "м",
        "o": "о",
        "p": "р",
        "t": "т",
        "u": "у",
        "x": "х",
        "y": "у",
        "0": "о",
        "3": "з",
        "4": "ч",
        "6": "б",
        "\u200b": None,
        "\u200c": None,
        "\u200d": None,
        "\ufeff": None,
        "\u2060": None,
    }
)
_PHONETIC_CONFUSABLES = str.maketrans(
    {
        "a": "а",
        "b": "б",
        "c": "с",
        "d": "д",
        "e": "е",
        "i": "и",
        "k": "к",
        "m": "м",
        "o": "о",
        "p": "п",
        "r": "р",
        "s": "с",
        "t": "т",
        "u": "у",
        "v": "в",
        "x": "х",
        "y": "у",
        "z": "з",
        "0": "о",
        "3": "з",
        "4": "ч",
        "6": "б",
        "\u200b": None,
        "\u200c": None,
        "\u200d": None,
        "\ufeff": None,
        "\u2060": None,
    }
)
_INTRA_WORD_PUNCTUATION = re.compile(r"(?<=\w)[^\w\s]+(?=\w)", flags=re.UNICODE)
_WORD_SPANS = re.compile(r"[^\W_]+", flags=re.UNICODE)
_PUNCTUATED_WORD_SPANS = re.compile(r"\w+(?:[^\w\s]+\w+)+", flags=re.UNICODE)
_CYRILLIC_TOKENS = re.compile(r"[а-яё]+", flags=re.IGNORECASE)
_LATIN_TOKENS = re.compile(r"[a-z]+", flags=re.IGNORECASE)
_PROFANITY_PATTERNS = tuple(
    re.compile(pattern, flags=re.IGNORECASE)
    for pattern in (
        r"бля[а-яё]*",
        r"пизд[а-яё]*",
        r"ху[йеюияё][а-яё]*",
        r"(?:еб|ёб|заеб|уеб|выеб|наеб|перееб|доеб|отъеб|съеб|въеб)[а-яё]*",
        r"муд(?:ак|ил|ня)[а-яё]*",
        r"сук(?:а|и|у|ой)|суч(?:ка|ки|ек|ар)[а-яё]*",
        r"гандон[а-яё]*",
        r"пид(?:ор|ар)[а-яё]*",
        r"долбоеб[а-яё]*",
        r"залуп[а-яё]*",
        r"говн[а-яё]*",
        r"дерьм[а-яё]*",
        r"чмо",
        r"мраз[а-яё]*",
        r"сволоч[а-яё]*",
        r"нах(?:уй|ер)[а-яё]*",
    )
)
_ENGLISH_PROFANITY_PATTERNS = tuple(
    re.compile(pattern, flags=re.IGNORECASE)
    for pattern in (
        r"fuck[a-z]*",
        r"shit[a-z]*",
        r"bitch[a-z]*",
        r"asshole[a-z]*",
        r"bastard[a-z]*",
        r"cunt[a-z]*",
        r"twat[a-z]*",
    )
)


def _is_profanity_token(token: str) -> bool:
    normalized = token.replace("ё", "е")
    patterns = _ENGLISH_PROFANITY_PATTERNS if normalized.isascii() else _PROFANITY_PATTERNS
    return any(pattern.fullmatch(normalized) for pattern in patterns)


def _tokens_contain_profanity(tokens: list[str]) -> bool:
    if any(_is_profanity_token(token) for token in tokens):
        return True

    # Also catch a common evasion where a swear word is typed one letter at a time.
    index = 0
    while index < len(tokens):
        if len(tokens[index]) != 1:
            index += 1
            continue
        end = index
        while end < len(tokens) and len(tokens[end]) == 1:
            end += 1
        if end - index >= 3 and _is_profanity_token("".join(tokens[index:end])):
            return True
        index = end
    return False


def contains_profanity(text: str) -> bool:
    """Screen Russian/English text for common profanity and simple obfuscations.

    This lexical check is deliberately local and deterministic, but it is not a
    complete semantic moderation system. Its word list should be reviewed with
    the customer and tested against the actual student vocabulary.
    """
    original = unicodedata.normalize("NFKC", text).casefold()
    if any(
        _is_profanity_token(token)
        for token in _LATIN_TOKENS.findall(_INTRA_WORD_PUNCTUATION.sub("", original))
    ):
        return True

    for translation in (_VISUAL_CONFUSABLES, _PHONETIC_CONFUSABLES):
        normalized = _INTRA_WORD_PUNCTUATION.sub("", original.translate(translation))
        tokens = [token.replace("ё", "е") for token in _CYRILLIC_TOKENS.findall(normalized)]
        if _tokens_contain_profanity(tokens):
            return True
    return False


def _candidate_contains_profanity(candidate: str) -> bool:
    normalized = unicodedata.normalize("NFKC", candidate).casefold()
    normalized = _INTRA_WORD_PUNCTUATION.sub("", normalized)
    for translation in ({}, _VISUAL_CONFUSABLES, _PHONETIC_CONFUSABLES):
        translated = normalized.translate(translation)
        latin_tokens = _LATIN_TOKENS.findall(translated)
        cyrillic_tokens = _CYRILLIC_TOKENS.findall(translated)
        if any(_is_profanity_token(token) for token in latin_tokens):
            return True
        if _tokens_contain_profanity(cyrillic_tokens):
            return True
    return False


def _profanity_spans(text: str) -> list[tuple[int, int]]:
    spans = [
        match.span()
        for pattern in (_WORD_SPANS, _PUNCTUATED_WORD_SPANS)
        for match in pattern.finditer(text)
        if _candidate_contains_profanity(match.group())
    ]

    words = list(_WORD_SPANS.finditer(text))
    index = 0
    while index < len(words):
        if len(unicodedata.normalize("NFKC", words[index].group())) != 1:
            index += 1
            continue
        end = index + 1
        while (
            end < len(words)
            and len(unicodedata.normalize("NFKC", words[end].group())) == 1
        ):
            end += 1
        if end - index >= 3:
            start_offset = words[index].start()
            end_offset = words[end - 1].end()
            if _candidate_contains_profanity(text[start_offset:end_offset]):
                spans.append((start_offset, end_offset))
        index = end

    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def sanitize_profanity(text: str) -> str:
    """Replace recognized profanity spans, preserving the rest of the query.

    The replacement marker is safe to send to retrieval/generation and tells the
    model not to reconstruct the hidden word. This remains a finite lexical
    sanitizer, not a semantic classifier.
    """
    if not contains_profanity(text):
        return text

    spans = _profanity_spans(text)
    if not spans:
        return REDACTED_PROFANITY_MARKER

    sanitized = text
    for start, end in reversed(spans):
        sanitized = f"{sanitized[:start]}{REDACTED_PROFANITY_MARKER}{sanitized[end:]}"
    return sanitized


def mask_profanity(text: str, fallback: str = MASKED_SOURCE_FRAGMENT) -> str:
    """Hide text if it contains lexically detected profanity."""
    return fallback if contains_profanity(text) else text
