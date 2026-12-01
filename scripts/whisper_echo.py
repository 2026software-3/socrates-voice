"""initial_prompt 的選擇，以及偵測 Whisper 把它當成辨識結果吐出來的情況（無語音或聲音很短、很不清楚時會發生）。"""
import re

COVERAGE = 0.9
MIN_PIECE = 2


def pick_prompt(request_prompt, default_prompt):
    return (request_prompt or "").strip() or (default_prompt or "").strip() or None


def _normalize(text):
    return re.sub(r"[\s\W_]", "", text)


def _coverage(text, prompt):
    covered = 0
    i = 0
    while i < len(text):
        longest = 0
        for j in range(len(text), i + MIN_PIECE - 1, -1):
            if text[i:j] in prompt:
                longest = j - i
                break
        if longest:
            covered += longest
            i += longest
        else:
            i += 1
    return covered / len(text)


def _has_repeat(text):
    n = len(text)
    return any(
        text.find(text[i : i + MIN_PIECE], i + MIN_PIECE) != -1 for i in range(n - MIN_PIECE)
    )


def is_prompt_echo(text, prompt):
    if not text or not prompt:
        return False
    body, ref = _normalize(text), _normalize(prompt)
    if len(body) < MIN_PIECE or _coverage(body, ref) < COVERAGE:
        return False
    return "、" in text or _has_repeat(body)
