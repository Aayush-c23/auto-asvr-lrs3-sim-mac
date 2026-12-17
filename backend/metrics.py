"""Text metrics: WER, CER, word-level diffs, Block2→Block3 change list."""
from __future__ import annotations

import difflib
import re
from typing import Any, Dict, List, Optional

_PUNCT_RE = re.compile(r"[^a-z0-9'\s]")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: Optional[str]) -> str:
    if not text:
        return ""
    t = text.lower().replace("’", "'").replace("'", "")
    t = _PUNCT_RE.sub(" ", t)
    return _SPACE_RE.sub(" ", t).strip()


def levenshtein_distance(a: List[Any], b: List[Any]) -> int:
    if a == b:
        return 0
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def word_error_rate(ref: str, hyp: str) -> float:
    ref_tokens = normalize_text(ref).split()
    hyp_tokens = normalize_text(hyp).split()
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    return levenshtein_distance(ref_tokens, hyp_tokens) / len(ref_tokens)


def char_error_rate(ref: str, hyp: str) -> float:
    ref_chars = list(normalize_text(ref).replace(" ", ""))
    hyp_chars = list(normalize_text(hyp).replace(" ", ""))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return levenshtein_distance(ref_chars, hyp_chars) / len(ref_chars)


def word_diff(ref: str, hyp: str) -> List[Dict[str, Any]]:
    """Word-level alignment. ops: equal | replace | delete | insert.

    Each item: {"op": str, "ref": str|None, "hyp": str|None}
    """
    ref_tokens = normalize_text(ref).split()
    hyp_tokens = normalize_text(hyp).split()
    matcher = difflib.SequenceMatcher(None, ref_tokens, hyp_tokens, autojunk=False)
    out: List[Dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                out.append({"op": "equal", "ref": ref_tokens[i1 + k], "hyp": hyp_tokens[j1 + k]})
        elif tag == "replace":
            n = max(i2 - i1, j2 - j1)
            for k in range(n):
                r = ref_tokens[i1 + k] if i1 + k < i2 else None
                h = hyp_tokens[j1 + k] if j1 + k < j2 else None
                if r is not None and h is not None:
                    out.append({"op": "replace", "ref": r, "hyp": h})
                elif r is not None:
                    out.append({"op": "delete", "ref": r, "hyp": None})
                else:
                    out.append({"op": "insert", "ref": None, "hyp": h})
        elif tag == "delete":
            for k in range(i1, i2):
                out.append({"op": "delete", "ref": ref_tokens[k], "hyp": None})
        elif tag == "insert":
            for k in range(j1, j2):
                out.append({"op": "insert", "ref": None, "hyp": hyp_tokens[k]})
    return out


def diff_changes(old_text: str, new_text: str) -> List[Dict[str, Any]]:
    """Compact list of changes from old_text to new_text for UI chips."""
    changes = []
    for item in word_diff(old_text, new_text):
        if item["op"] == "equal":
            continue
        if item["op"] == "replace":
            changes.append({"op": "replace", "from": item["ref"], "to": item["hyp"]})
        elif item["op"] == "insert":
            changes.append({"op": "insert", "from": None, "to": item["hyp"]})
        elif item["op"] == "delete":
            changes.append({"op": "delete", "from": item["ref"], "to": None})
    return changes


def evaluate(
    ref_text: Optional[str],
    hyp_text: Optional[str],
    has_audio: bool = True,
) -> Dict[str, Any]:
    ref_text = (ref_text or "").strip()
    hyp_text = (hyp_text or "").strip()

    if not has_audio or (not ref_text and not hyp_text):
        return {
            "has_audio": False if not has_audio else True,
            "ref_text": ref_text,
            "hyp_text": hyp_text,
            "wer": None,
            "cer": None,
            "wer_pct": None,
            "cer_pct": None,
            "match_status": "SILENT INPUT" if not has_audio else "NO PREDICTION",
            "diff": [],
            "note": (
                "Silent video — no audio track to compare"
                if not has_audio
                else "No decoded sentence available to compare"
            ),
        }

    wer = word_error_rate(ref_text, hyp_text)
    cer = char_error_rate(ref_text, hyp_text)
    diff = word_diff(ref_text, hyp_text)

    if wer <= 1e-9:
        status = "PERFECT MATCH"
    elif wer <= 0.15:
        status = "HIGH ACCURACY"
    else:
        status = "PARTIAL MATCH"

    return {
        "has_audio": True,
        "ref_text": ref_text,
        "hyp_text": hyp_text,
        "wer": round(wer, 4),
        "cer": round(cer, 4),
        "wer_pct": round(wer * 100, 2),
        "cer_pct": round(cer * 100, 2),
        "match_status": status,
        "diff": diff,
        "note": "",
    }
