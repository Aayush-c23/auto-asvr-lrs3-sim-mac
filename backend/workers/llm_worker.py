"""Block 3 LLM post-processor: phoneme-guided viseme/homophone correction.

Backend cascade (first reachable wins):
  1. OpenAI-compatible API     (LLM_API_KEY + LLM_API_BASE, e.g. Groq)
  2. Local Ollama              (auto-probed, 2s timeout)
  3. Lightweight linguistic fallback (tagged `fallback_rule_cleaner`)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config, metrics  # noqa: E402

SYSTEM_PROMPT = (
    "You are the final text-correction stage of a visual lip-reading (VSR) pipeline. "
    "You receive a draft sentence from a visual speech model (often ALL CAPS and unpunctuated), "
    "a phoneme stream derived from that draft, and optional visual evidence: alternative CTC "
    "hypotheses, raw CTC tokens, and low-confidence words.\n\n"
    "Your job: turn the draft into the most plausible fluent English sentence the speaker actually said.\n"
    "- Fix likely viseme/homophone confusions using sentence CONTEXT. Lip-reading mistakes often look "
    "semantically absurd: e.g. 'I AM EATING HOST' -> 'I am eating oats.', 'WE NEED TO FIX THE PORK' -> "
    "'We need to fix the work.' Use the surrounding words to spot and repair such substitutions.\n"
    "- Make MINIMAL edits: keep every word that already makes sense in context. Never paraphrase, "
    "summarise, add new content, or reorder clauses. Only replace a word when it is clearly implausible "
    "in context or the evidence strongly supports one specific correction.\n"
    "- Convert ALL-CAPS text to normal sentence case (keep 'I', proper nouns, acronyms), fix punctuation, "
    "contractions and a/an, and correct obvious grammar slips.\n"
    "- If the draft is already plausible, leave the wording unchanged (only casing/punctuation).\n"
    "- The alternative hypotheses and raw tokens are NOISY model output; use them only as hints when "
    "resolving an implausible word.\n"
    "Return ONLY strict JSON with the shape: "
    '{"refined": "final sentence", "changes": [{"from": "old", "to": "new", "reason": "why"}]}'
)

ATTEMPT_NOTES: List[str] = []


def _extract_json(text: str) -> Optional[dict]:
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(cleaned[start : end + 1])
        except Exception:
            return None
    return None


def _guard_minimal_edits(draft: str, refined: str) -> Tuple[bool, str]:
    """Reject LLM rewrites that drift too far from the visual draft."""
    draft_words = metrics.normalize_text(draft).split()
    refined_words = metrics.normalize_text(refined).split()
    if not refined_words:
        return False, "empty refined sentence"
    if not draft_words:
        return True, ""
    edits = metrics.levenshtein_distance(draft_words, refined_words)
    max_edits = min(8, max(2, int(round(0.25 * len(draft_words)))))
    if edits > max_edits:
        return False, f"too many word edits ({edits} > {max_edits})"
    if len(refined_words) > max(len(draft_words) + 4, int(len(draft_words) * 2.5)):
        return False, "output too long"
    if len(refined_words) < max(1, int(round(len(draft_words) * 0.4))):
        return False, "output too short"
    return True, ""


def _normalize_llm_result(data: Optional[dict], sentence: str) -> Optional[Tuple[str, List[dict]]]:
    if not isinstance(data, dict):
        return None
    refined = data.get("refined") or data.get("sentence") or data.get("text")
    if not isinstance(refined, str) or not refined.strip():
        return None
    refined = refined.strip()
    ok, _reason = _guard_minimal_edits(sentence, refined)
    if not ok:
        return None
    changes = data.get("changes")
    if not isinstance(changes, list) or not changes:
        changes = metrics.diff_changes(sentence, refined)
    else:
        clean_changes = []
        for c in changes:
            if isinstance(c, dict):
                clean_changes.append(
                    {
                        "op": c.get("op", "replace"),
                        "from": c.get("from"),
                        "to": c.get("to"),
                        "reason": c.get("reason", ""),
                    }
                )
        changes = clean_changes or metrics.diff_changes(sentence, refined)
    return refined, changes


def _format_context(context: Optional[dict]) -> str:
    if not isinstance(context, dict):
        return ""
    sections: List[str] = []
    low = context.get("low_confidence_words") or []
    if isinstance(low, list) and low:
        parts = []
        for item in low[:6]:
            if isinstance(item, dict):
                word = str(item.get("word", "")).strip()
                conf = item.get("confidence")
                if word:
                    parts.append(f"{word} ({float(conf):.2f})" if isinstance(conf, (int, float)) else word)
        if parts:
            sections.append("LOW-CONFIDENCE WORDS (visual model was unsure): " + ", ".join(parts))
    nbest = context.get("nbest") or []
    if isinstance(nbest, list) and nbest:
        alts = [str(a).strip() for a in nbest[:3] if str(a).strip()]
        if alts:
            lines = ["ALTERNATIVE VISUAL CTC HYPOTHESES (noisy, may be wrong):"]
            lines.extend(f"{i}. {alt}" for i, alt in enumerate(alts, 1))
            sections.append("\n".join(lines))
    raw = context.get("raw_tokens")
    if raw:
        if isinstance(raw, list):
            raw_s = " ".join(str(t) for t in raw[:160])
        else:
            raw_s = str(raw)[:1200]
        if raw_s.strip():
            sections.append("RAW CTC TOKEN STREAM (▁ = word start):\n" + raw_s)
    return "\n\n".join(sections)


def _build_user_prompt(phonemes: str, sentence: str, context: Optional[dict] = None) -> str:
    prompt = (
        "DRAFT SENTENCE (Block 2, greedy visual CTC — may contain homophone/viseme errors):\n"
        f"{sentence}\n\n"
        "PHONEMES (ARPAbet derived from the draft; may reflect recognition errors):\n"
        f"{phonemes or '(none)'}"
    )
    context_block = _format_context(context)
    if context_block:
        prompt += "\n\nVISUAL EVIDENCE (noisy — use only as hints):\n" + context_block
    prompt += (
        "\n\nReturn the refined JSON now. Make only the minimal edits needed; "
        "if the draft is already plausible, keep its words and only fix casing/punctuation."
    )
    return prompt


def try_openai_api(phonemes: str, sentence: str, context: Optional[dict] = None) -> Optional[Dict[str, Any]]:
    cfg = config.llm_config_info()
    if not cfg["api_configured"]:
        return None
    base = str(cfg["api_base"]).rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    payload = {
        "model": cfg["api_model"],
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(phonemes, sentence, context)},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            # Some OpenAI-compatible gateways (e.g. Groq/Cloudflare) block Python's default UA.
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
            ),
            "Authorization": f"Bearer {os.getenv('LLM_API_KEY', '').strip()}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        content = data["choices"][0]["message"]["content"]
        parsed = _normalize_llm_result(_extract_json(content), sentence)
        if parsed is None:
            ATTEMPT_NOTES.append("openai_api: response failed JSON/guard validation")
            return None
        refined, changes = parsed
        return {
            "refined": refined,
            "changes": changes,
            "backend": "openai_compatible_api",
            "note": f"{cfg['api_model']} via {base}",
        }
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="ignore")
        except Exception:
            body = ""
        body = re.sub(r"\s+", " ", body)[:180].strip()
        ATTEMPT_NOTES.append(f"openai_api: HTTP {exc.code} {body}".strip())
        return None
    except Exception as exc:
        ATTEMPT_NOTES.append(f"openai_api: {type(exc).__name__}: {str(exc)[:160]}")
        return None


def try_ollama(phonemes: str, sentence: str, context: Optional[dict] = None) -> Optional[Dict[str, Any]]:
    cfg = config.llm_config_info()
    host = cfg["ollama_host"].rstrip("/")
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=2.0) as resp:
            tags = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        return None

    names = [m.get("name") for m in tags.get("models", []) if isinstance(m, dict) and m.get("name")]
    if not names:
        return None
    preferred = cfg["ollama_model"]
    model = preferred if preferred in names else names[0]
    prompt = (
        SYSTEM_PROMPT
        + "\n\n"
        + _build_user_prompt(phonemes, sentence, context)
    )
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2},
    }
    req = urllib.request.Request(
        f"{host}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=35) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        parsed = _normalize_llm_result(_extract_json(data.get("response", "")), sentence)
        if parsed is None:
            ATTEMPT_NOTES.append(f"ollama: response failed JSON/guard validation")
            return None
        refined, changes = parsed
        return {
            "refined": refined,
            "changes": changes,
            "backend": f"ollama:{model}",
            "note": f"Local Ollama model {model}",
        }
    except Exception as exc:
        ATTEMPT_NOTES.append(f"ollama: {type(exc).__name__}: {str(exc)[:140]}")
        return None


# ---------------------------------------------------------------------------
# Lightweight linguistic fallback
# ---------------------------------------------------------------------------

_CONTRACTIONS = {
    "im": "I'm",
    "ive": "I've",
    "id": "I'd",
    "ill": "I'll",
    "dont": "don't",
    "cant": "can't",
    "wont": "won't",
    "doesnt": "doesn't",
    "didnt": "didn't",
    "isnt": "isn't",
    "arent": "aren't",
    "wasnt": "wasn't",
    "werent": "weren't",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hadnt": "hadn't",
    "wouldnt": "wouldn't",
    "couldnt": "couldn't",
    "shouldnt": "shouldn't",
    "thats": "that's",
    "theres": "there's",
    "whats": "what's",
    "lets": "let's",
    "hes": "he's",
    "shes": "she's",
    "theyre": "they're",
    "youre": "you're",
    "weve": "we've",
    "theyve": "they've",
    "youve": "you've",
    "whos": "who's",
    "couldve": "could've",
    "wouldve": "would've",
    "shouldve": "should've",
    "gonna": "going to",
    "wanna": "want to",
    "gotta": "got to",
    "kinda": "kind of",
    "sorta": "sort of",
    "lemme": "let me",
    "gimme": "give me",
    "dunno": "don't know",
    "alot": "a lot",
    "cuz": "because",
    "coz": "because",
}

_VOWEL_SOUND_EXCEPTIONS = {"university", "unicorn", "uniform", "union", "unit", "user", "useful", "one", "once", "european", "ukulele"}

_PROPER_CASE = {
    "american": "American",
    "americans": "Americans",
    "democrats": "Democrats",
    "republicans": "Republicans",
    "congress": "Congress",
    "thanksgiving": "Thanksgiving",
    "christmas": "Christmas",
    "washington": "Washington",
}


def fallback_cleaner(sentence: str, phonemes: str) -> Dict[str, Any]:
    original = (sentence or "").strip()
    if not original:
        return {"refined": "", "changes": [], "backend": "fallback_rule_cleaner", "note": "Empty input sentence."}

    text = re.sub(r"\s+", " ", original).strip()
    letters = [c for c in text if c.isalpha()]
    if letters and sum(1 for c in letters if c.isupper()) / len(letters) > 0.85:
        text = text.lower()
        text = re.sub(r"\bi\b", "I", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)

    tokens = text.split(" ")
    out_tokens: List[str] = []
    i = 0
    while i < len(tokens):
        raw = tokens[i]
        core = re.sub(r"^[^A-Za-z']+|[^A-Za-z']+$", "", raw)
        lower = core.lower()
        if lower in _CONTRACTIONS:
            replacement = _CONTRACTIONS[lower]
            new_token = raw.replace(core, replacement)
            out_tokens.append(new_token)
            i += 1
            continue
        if lower == "i":
            out_tokens.append(raw.replace(core, "I"))
            i += 1
            continue
        if lower in ("a", "an") and i + 1 < len(tokens):
            next_core = re.sub(r"[^A-Za-z]", "", tokens[i + 1]).lower()
            if next_core:
                starts_vowel = next_core[0] in "aeiou"
                if next_core in _VOWEL_SOUND_EXCEPTIONS or next_core.startswith(("uni", "use", "eu")):
                    starts_vowel = False
                if lower == "a" and starts_vowel:
                    out_tokens.append(raw.replace(core, "an"))
                    i += 1
                    continue
                if lower == "an" and not starts_vowel:
                    out_tokens.append(raw.replace(core, "a"))
                    i += 1
                    continue
        out_tokens.append(raw)
        i += 1

    refined = " ".join(out_tokens)
    refined = re.sub(r"\s+", " ", refined).strip()
    if refined:
        refined = refined[0].upper() + refined[1:]
    if refined and refined[-1] not in ".!?":
        refined += "."
    for lower_word, proper_word in _PROPER_CASE.items():
        refined = re.sub(rf"\b{lower_word}\b", proper_word, refined)

    changes = metrics.diff_changes(original, refined)
    return {
        "refined": refined,
        "changes": changes,
        "backend": "fallback_rule_cleaner",
        "note": "Rule-based linguistic cleanup (no LLM backend reachable).",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phonemes", default="")
    ap.add_argument("--sentence", default="")
    ap.add_argument("--output", required=True)
    ap.add_argument("--context", default=None, help="optional JSON with nbest / raw_tokens / low-confidence words")
    args = ap.parse_args()

    started = time.perf_counter()
    phonemes = args.phonemes or ""
    sentence = (args.sentence or "").strip()
    context: Optional[dict] = None
    if args.context:
        try:
            loaded = json.loads(Path(args.context).read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                context = loaded
        except Exception:
            context = None
    cfg = config.llm_config_info()
    manual_hint = (
        "Enable a real LLM backend: set LLM_API_KEY + LLM_API_BASE in .env (e.g. Groq), "
        f"or run local Ollama (ollama run {cfg['ollama_model']})."
    )

    if not sentence:
        result = {
            "status": "skipped",
            "refined": "",
            "changes": [],
            "backend": "none",
            "note": "No initial sentence to refine (visual CTC produced no text).",
            "manual_hint": manual_hint,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("RESULT " + json.dumps(result), flush=True)
        return 0

    tried: List[str] = []
    chosen: Optional[Dict[str, Any]] = None
    ATTEMPT_NOTES.clear()

    for name, fn in (
        ("openai_api", lambda: try_openai_api(phonemes, sentence, context)),
        ("ollama", lambda: try_ollama(phonemes, sentence, context)),
    ):
        tried.append(name)
        try:
            res = fn()
        except Exception as exc:
            ATTEMPT_NOTES.append(f"{name}: {type(exc).__name__}: {str(exc)[:140]}")
            res = None
        if res:
            chosen = res
            break

    if chosen is None:
        chosen = fallback_cleaner(sentence, phonemes)
        chosen["manual_hint"] = manual_hint
        if ATTEMPT_NOTES:
            summary = "; ".join(ATTEMPT_NOTES[:2])
            if len(summary) > 240:
                summary = summary[:237] + "..."
            chosen["note"] = f"Rule-based cleanup (LLM failed: {summary})."

    result = {
        "status": "ok",
        "refined": chosen["refined"],
        "changes": chosen.get("changes", []),
        "backend": chosen["backend"],
        "note": chosen.get("note", ""),
        "backends_tried": tried,
        "attempt_notes": list(ATTEMPT_NOTES),
        "is_fallback": chosen["backend"] == "fallback_rule_cleaner",
        "manual_hint": chosen.get("manual_hint", ""),
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    }
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
