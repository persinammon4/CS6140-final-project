"""features.py: turn ONE chatbot response (text) into 6 numbers.

Pure Python + NumPy (plus the standard `re` module), so it runs unchanged inside AWS Lambda.
These are the same definitions used to build `features_raw.parquet` in the week-1 notebook.

The 6 numbers, in this fixed order (also stored in scaler.json as `feature_names`):
    0 log_words    log(1 + number of words in the whole response)
    1 log_headers  log(1 + number of markdown header lines), counted outside code blocks
    2 log_bullets  log(1 + number of list-item lines), counted outside code blocks
    3 log_bold     log(1 + number of **bold** pairs), counted outside code blocks
    4 log_code     log(1 + number of code blocks)
    5 refusal      1 if a refusal phrase appears in the first 300 characters, else 0 (a rule of thumb, noisy)
"""
import re

import numpy as np

# The fixed order of the 6 features. Everything else (weights, scaler, spec) follows this order.
FEATURE_NAMES = ["log_words", "log_headers", "log_bullets", "log_bold", "log_code", "refusal"]

# ---- Patterns (regular expressions): re.compile builds each pattern once so it can be reused fast. ----
# ^ = start of a line; \s = whitespace; {0,3} = 0 to 3 times; {1,6} = 1 to 6 times.
HEADER = re.compile(r"^\s{0,3}#{1,6}\s")                 # a markdown heading: up to 3 spaces, 1-6 '#' signs, then a space
BULLET = re.compile(r"^\s*(?:[-*+\u2022]|\d+[.)])\s+")   # a list item: starts with -, *, +, a bullet dot, or a number then . or )
BOLD = re.compile(r"\*\*[^*\n]+\*\*")                    # **bold text** (no '*' or line break inside)
# Refusal phrases such as "I can't help", "I cannot", "I won't", "I'm unable to", "sorry, but I", "as an AI".
# re.I = ignore upper/lower case. \u2019 is the curly apostrophe.
REFUSAL = re.compile(
    r"(i\s*(?:can[\u2019']?t|cannot|won[\u2019']?t)\s+(?:help|assist|provide|do|fulfill|comply|create|generate|write|continue)"
    r"|i[\u2019']?m\s+(?:unable|not able)\s+to|i\s+am\s+(?:unable|not able)\s+to"
    r"|(?:sorry|apologi[sz]e),?\s+but\s+i|as an ai)", re.I)


def strip_code(text):
    """Remove ``` code blocks (and an unclosed trailing block), so code lines are not counted as headers or bullets."""
    # Delete everything between a pair of ``` fences. re.S lets '.' match line breaks too; '.*?' = as little as possible.
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    # If a lone ``` remains (a block that was never closed), drop everything from it to the end.
    i = text.find("```")
    return text if i == -1 else text[:i]


def count_features(text, strip=True):
    """Return the raw counts (words, headers, bullets, bold, code_blocks) for one response."""
    if text is None:
        return (0,0,0,0,0)

    plain = strip_code(text) if strip else text      # text with code blocks removed (or kept, if strip=False)
    lines = plain.split("\n")                        # headers and bullets are decided line by line
    return (len(text.split()),                              # words: split on whitespace, whole response (code included)
            sum(bool(HEADER.match(l)) for l in lines),      # headers: lines matching the header pattern
            sum(bool(BULLET.match(l)) for l in lines),      # bullets: lines matching the bullet pattern
            len(BOLD.findall(plain)),                       # bold: number of **...** pairs
            text.count("```") // 2)                         # code blocks: fences come in pairs, so count // 2


def refusal_flag(text):
    """1 if a refusal phrase appears in the first 300 characters, else 0 (refusals usually open the reply)."""
    return int(bool(REFUSAL.search(text[:300])))


def response_features(text):
    """The 6 features of one response as a NumPy array of shape (6,), in the order of FEATURE_NAMES.
    The 5 counts go through log(1 + count) (np.log1p); the refusal flag stays 0 or 1."""
    words, headers, bullets, bold, code = count_features(text)
    logs = np.log1p(np.array([words, headers, bullets, bold, code], dtype=float))   # log(1 + count) for the 5 counts
    if text is None:
        return np.concatenate([logs, [0]])                      # then the refusal flag 
    return np.concatenate([logs, [float(refusal_flag(text))]])                      # then the refusal flag
