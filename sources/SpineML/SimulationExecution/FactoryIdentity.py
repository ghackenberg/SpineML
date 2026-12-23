"""Recognize the same Python factory after Git's LF/CRLF checkout conversion."""

import hashlib
from pathlib import Path


def model_file_hashes(path: str | Path) -> frozenset[str]:
    """Accept raw bytes or only a Python source line-ending conversion.

    Nothing is stripped or reformatted: whitespace, values, comments, encoding
    and the final newline must still match. Non-Python files remain byte-exact.
    The saved manifest and its original fingerprint are never changed.
    """
    path = Path(path)
    raw = path.read_bytes()
    variants = {raw}
    if path.suffix.lower() == ".py":
        lf_variant = raw.replace(b"\r\n", b"\n")
        crlf_variant = lf_variant.replace(b"\n", b"\r\n")
        variants.add(lf_variant)
        variants.add(crlf_variant)

    hashes = set()
    for variant in variants:
        variant_hash = hashlib.sha256(variant).hexdigest()
        hashes.add(variant_hash)
    return frozenset(hashes)


def model_file_matches(path: str | Path, expected: str) -> bool:
    if not isinstance(expected, str):
        return False
    return expected in model_file_hashes(path)
