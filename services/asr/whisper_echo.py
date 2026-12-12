"""initial_prompt 的選擇，以及偵測 Whisper 把它當成辨識結果吐出來的情況（無語音或聲音很短、很不清楚時會發生）。"""

import re

MIN_SHARE_IN_PROMPT_PIECES = 0.9
MIN_PIECE_LEN = 2


def pick_prompt(request_prompt, default_prompt):
    return (request_prompt or "").strip() or (default_prompt or "").strip() or None


def _normalize(text):
    return re.sub(r"[\s\W_]", "", text)


def _share_in_prompt_pieces(text, prompt):
    covered = 0
    i = 0
    while i < len(text):
        longest = 0
        for j in range(len(text), i + MIN_PIECE_LEN - 1, -1):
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
        text.find(text[i : i + MIN_PIECE_LEN], i + MIN_PIECE_LEN) != -1
        for i in range(n - MIN_PIECE_LEN)
    )


def _has_leak_signature(text, body):
    return "、" in text or _has_repeat(body)


def is_prompt_echo(text, prompt):
    if not text or not prompt:
        return False
    body, ref = _normalize(text), _normalize(prompt)
    if len(body) < MIN_PIECE_LEN:
        return False
    mostly_prompt = _share_in_prompt_pieces(body, ref) >= MIN_SHARE_IN_PROMPT_PIECES
    return mostly_prompt and _has_leak_signature(text, body)
