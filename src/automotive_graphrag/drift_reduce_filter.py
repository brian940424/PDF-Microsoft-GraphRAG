"""Clean DRIFT intermediate answers before GraphRAG reduces them into the final answer (F-43).

Each DRIFT follow-up answers from a narrow slice of the context, so many of its answers say
what that slice does not contain ("提供的資料未說明…"), and some say only that. The reduce
step copies such remarks into the final answer, where the judges count them as unsupported
claims, and the many empty answers dilute the facts a few others found. This module drops
those clauses, and every answer left without content, keeping the rest unchanged.
"""

from __future__ import annotations

import re
from typing import Any

_SUBJECT = r"(?:資料|資訊|摘要|手冊|原文|來源|內容|段落|報告|文件|程序|context|data|source|report|manual|passage)"
_VERB = r"(?:說明|列出|列明|提供|指定|載明|明確|記載|提及|包含|涵蓋|給出|描述|指出)"
_MISSING = (
    rf"(?:未{_VERB}|沒有{_VERB}"
    r"|並未|不足以|無法(?:判定|確認|判斷|得知|據此|斷定|回答|說明|整理|提供)|不宜臆造)"
)
_MISSING_EN = (
    r"(?:(?:does|do|did) not (?:specify|mention|provide|list|include|state|describe|contain|say)"
    r"|(?:is|are) not (?:specified|mentioned|provided|listed|included|stated|described)"
    r"|no (?:information|details?|data) (?:is|are|was|were) (?:provided|given|available)"
    r"|cannot be determined)"
)
# A remark that the material lacks something; the subject sits a short way before the verb.
_REMARK = re.compile(
    rf"{_SUBJECT}[^。！？；;\n]{{0,16}}?{_MISSING}|{_SUBJECT}[^.!?;\n]{{0,40}}?{_MISSING_EN}"
    rf"|無法據此"
    # "…，但沒有說明…": the subject is in the clause before the contrast.
    rf"|(?:^|[，,]\s*)(?:但|不過|然而|惟)並?(?:沒有|未){_VERB}",
    re.IGNORECASE,
)
# Wider than _REMARK, for detection only (gap_remarks): the subject may sit clauses earlier
# ("資料只說…，未說明…") and an adverb may split the verb ("資料未明文規定"). "未要求" and a bare
# "未規定" are left out: they usually answer that something is not needed.
_GAP = re.compile(
    rf"{_SUBJECT}[^。！？\n]*?(?:並未|未|沒有)"
    rf"(?:另外|另行|直接|進一步|具體|逐一|分別|特別)?(?:{_VERB}|明文|明說|明訂|記錄|提到|註明|標明|交代|區分)",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"[^。！？!?\n]*?(?:[。！？!?]+|\.(?=\s|$)|\n|$)")
# Citations follow the full stop of the sentence they support, so they open the next match.
_CITATION_PREFIX = re.compile(r"^[ \t]*(?:\[Data:[^\]]*\][ \t]*)+")
_ENDING = re.compile(r"(?:[。！？!?]+|\.)\s*$|\n$")
# Clauses joined to a fact by a contrast ("…；但資料沒有列出…") are judged one by one.
_CLAUSE = re.compile(r"[；;]|，(?=但|不過|然而|惟)|, (?=but |however)", re.IGNORECASE)
_CONTENT = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]")
# Fewer content characters than this left over means the answer said nothing else.
MIN_CONTENT_CHARS = 15


def strip_remarks(text: str) -> tuple[str, list[str]]:
    """The text without clauses that remark on missing material, and the clauses removed."""
    removed: list[str] = []
    kept_sentences: list[str] = []
    # A citation covers the sentences since the previous one; it goes only if all of them went.
    kept_since_citation = removed_since_citation = False
    for match in _SENTENCE.finditer(text):
        sentence = match.group(0)
        citation = _CITATION_PREFIX.match(sentence)
        if citation:
            if kept_since_citation or not removed_since_citation:
                kept_sentences.append(citation.group(0))
            kept_since_citation = removed_since_citation = False
            sentence = sentence[citation.end():]
        if not sentence:
            continue
        if not _REMARK.search(sentence):
            kept_sentences.append(sentence)
            kept_since_citation = kept_since_citation or bool(_CONTENT.search(sentence))
            continue
        removed_since_citation = True
        pieces = _split_clauses(sentence)
        kept = [piece for piece in pieces if not _REMARK.search(piece)]
        removed.extend(piece.strip(" ，,；;。") for piece in pieces if _REMARK.search(piece))
        if kept:
            joined = "".join(kept).rstrip(" ，,；;")
            ending = _ENDING.search(sentence)
            if ending and not _ENDING.search(joined):
                joined += ending.group(0)
            kept_sentences.append(joined)
            kept_since_citation = True
        elif sentence.endswith("\n"):
            kept_sentences.append("\n")
    cleaned = re.sub(r"\n{3,}", "\n\n", "".join(kept_sentences)).strip()
    return cleaned, [clause for clause in removed if clause]


def gap_remarks(text: str) -> list[str]:
    """What an answer says the material does not state; used to decide on a follow-up search (F-52).

    Broader than ``strip_remarks``, which deletes text and must stay narrow: a false hit here only
    costs one more search.
    """
    removed = strip_remarks(text)[1]
    if removed:
        return removed
    sentences = (_CITATION_PREFIX.sub("", match.group(0)).strip() for match in _SENTENCE.finditer(text))
    return [sentence for sentence in sentences if _GAP.search(sentence)]


def _split_clauses(sentence: str) -> list[str]:
    pieces: list[str] = []
    start = 0
    for match in _CLAUSE.finditer(sentence):
        pieces.append(sentence[start:match.end()])
        start = match.end()
    pieces.append(sentence[start:])
    return [piece for piece in pieces if piece]


def has_content(text: str) -> bool:
    # Markdown headings and emphasis alone are not content.
    body = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    return len(_CONTENT.findall(body)) >= MIN_CONTENT_CHARS


def clean_response_state(response_state: Any) -> dict[str, Any]:
    """Clean the answers GraphRAG is about to reduce, in place; return what was changed.

    GraphRAG hands the same ``response_state`` to the callbacks and then to the reduce step,
    so editing it here changes the reduce input. An answer left without content is set to
    None, which the reduce step skips. If that would leave no answer at all, nothing changes.
    """
    report: dict[str, Any] = {"removed_clauses": 0, "dropped_ids": [], "trimmed_ids": []}
    if not isinstance(response_state, dict):
        return report
    nodes = [node for node in response_state.get("nodes") or [] if isinstance(node, dict) and node.get("answer")]
    changes: list[tuple[dict[str, Any], str | None, int]] = []
    for node in nodes:
        cleaned, removed = strip_remarks(str(node["answer"]))
        if not removed:
            continue
        changes.append((node, cleaned if has_content(cleaned) else None, len(removed)))
    kept = len(nodes) - sum(1 for _node, answer, _count in changes if answer is None)
    if nodes and kept == 0:
        report["skipped"] = "every answer would be dropped"
        return report
    for node, answer, count in changes:
        node["answer"] = answer
        report["removed_clauses"] += count
        report["dropped_ids" if answer is None else "trimmed_ids"].append(node.get("id"))
    report["answers_before"] = len(nodes)
    report["answers_after"] = kept
    return report
