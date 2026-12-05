"""Frequency shortlist and tokenizer verification for Qwen4-Exp / Qwen4-MoE targets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from lumenfold.serve.convert.common.checkpoint import tokenizer_domain
from lumenfold.serve.convert.common.draft_head import (
    DraftHeadContext,
    compute_shortlist as _compute_shortlist,
    load_total_counts,
    materialize_draft_head,
    materialize_draft_head_token_ids,
    read_special_ids,
    select_shortlist,
)

DRAFT_HEAD_OBJECT = "text/draft_head"
DRAFT_HEAD_TOKEN_IDS_OBJECT = "text/draft_head_token_ids"
DEFAULT_RANKING = Path("freq_corpus/fixtures/ranking/ranking.train.counts.i64")


def _tools_root() -> Path:
    return Path(__file__).resolve().parents[2] / "tools"


def byte_decoder() -> dict[str, int]:
    """GPT-2 printable byte-level BPE unicode -> byte inverse map."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    stand_ins = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            stand_ins.append(256 + extra)
            extra += 1
    return {chr(code): byte for byte, code in zip(printable, stand_ins)}


def decode_bpe_token(token: str, decoder: dict[str, int]) -> str:
    """Decode a ByteLevel BPE vocabulary string into UTF-8 text."""
    try:
        return bytes(decoder[ch] for ch in token).decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return token


def resolve_ranking_path(ranking_path: str | Path) -> Path:
    ranking = Path(ranking_path)
    if not ranking.is_absolute() and not ranking.exists():
        ranking = _tools_root() / ranking_path
    return ranking


def verify_manifest_top_tokens(
    ranking_path: str | Path,
    vocab: int,
    token_at_id: Callable[[int], str | None],
) -> Path | None:
    """Verify bundled ranking provenance by checking every manifest top_token at its exact ID.

    Reserialized Hugging Face `tokenizer.json` files (e.g. different `merges` formatting) keep
    exact token-to-ID assignments while changing the file SHA-256. Confirming every attested
    top token across English, Chinese, Cyrillic, code, and punctuation proves the same BPE ID
    map before applying the bundled counts.
    """
    ranking = resolve_ranking_path(ranking_path)
    manifest_path = ranking.with_name(ranking.name.removesuffix(".counts.i64") + ".manifest.json")
    if not ranking.is_file() or not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    if not isinstance(manifest, dict) or manifest.get("vocab") != vocab:
        return None
    top = manifest.get("top_tokens") or []
    if not isinstance(top, list) or not top:
        return None
    decoder = byte_decoder()
    for entry in top:
        if not isinstance(entry, dict) or "id" not in entry or "token" not in entry:
            return None
        token_id = int(entry["id"])
        raw = token_at_id(token_id)
        if raw is None:
            return None
        if raw != entry["token"] and decode_bpe_token(raw, decoder) != entry["token"]:
            return None
    return ranking


def _tokenizer_id_map(tokenizer_dir: Path) -> dict[int, str] | None:
    tok_path = tokenizer_dir / "tokenizer.json"
    if not tok_path.is_file():
        return None
    try:
        data = json.loads(tok_path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    vocab_map = (data.get("model") or {}).get("vocab")
    if not isinstance(vocab_map, dict):
        return None
    id_to_token: dict[int, str] = {int(tid): tok for tok, tid in vocab_map.items()}
    for entry in data.get("added_tokens") or ():
        if isinstance(entry, dict) and "id" in entry and "content" in entry:
            id_to_token[int(entry["id"])] = str(entry["content"])
    return id_to_token


def compute_shortlist(ranking_path, tokenizer_dir, *, geometry) -> DraftHeadContext:
    domain = tokenizer_domain(tokenizer_dir)
    if domain != geometry.token_domain:
        raise ValueError("resolved token domain disagrees with the checkpoint tokenizer")
    ranking = Path(ranking_path)
    is_default = (
        ranking == DEFAULT_RANKING
        or resolve_ranking_path(ranking).resolve() == (_tools_root() / DEFAULT_RANKING).resolve()
    )
    ctx = _compute_shortlist(
        ranking_path,
        tokenizer_dir,
        n=geometry.draft_vocab,
        vocab=geometry.vocab,
        tokenizer_vocab_size=domain,
        require_tokenizer_match=is_default,
    )
    if ctx.ranking is not None or not is_default:
        return ctx
    id_map = _tokenizer_id_map(Path(tokenizer_dir))
    if id_map is None:
        return ctx
    verified = verify_manifest_top_tokens(ranking_path, geometry.vocab, id_map.get)
    if verified is None:
        return ctx
    return _compute_shortlist(
        verified,
        tokenizer_dir,
        n=geometry.draft_vocab,
        vocab=geometry.vocab,
        tokenizer_vocab_size=domain,
        require_tokenizer_match=False,
    )


__all__ = [
    "DEFAULT_RANKING",
    "DRAFT_HEAD_OBJECT",
    "DRAFT_HEAD_TOKEN_IDS_OBJECT",
    "DraftHeadContext",
    "byte_decoder",
    "compute_shortlist",
    "decode_bpe_token",
    "load_total_counts",
    "materialize_draft_head",
    "materialize_draft_head_token_ids",
    "read_special_ids",
    "select_shortlist",
    "verify_manifest_top_tokens",
]
