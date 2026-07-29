"""ANSI/AAMI EC57 beat-class grouping for MIT-BIH annotation symbols.

The five AAMI classes:

    N  normal / bundle-branch-block / nodal / atrial escape
    S  supraventricular ectopic beat
    V  ventricular ectopic beat
    F  fusion of ventricular and normal beat
    Q  unknown / paced / unclassifiable

Annotation symbols that are not beat labels (rhythm markers, signal-quality
markers, etc.) map to ``None`` and are dropped during segmentation.
"""

from __future__ import annotations

from typing import Dict, List, Optional

AAMI_CLASSES: List[str] = ["N", "S", "V", "F", "Q"]
AAMI_INDEX: Dict[str, int] = {c: i for i, c in enumerate(AAMI_CLASSES)}

AAMI_LONG_NAMES: Dict[str, str] = {
    "N": "Normal beat",
    "S": "Supraventricular ectopic beat",
    "V": "Ventricular ectopic beat",
    "F": "Fusion beat",
    "Q": "Unknown / paced beat",
}

# MIT-BIH annotation symbol -> AAMI class
SYMBOL_TO_AAMI: Dict[str, str] = {
    # --- N ---
    "N": "N",  # normal beat
    "L": "N",  # left bundle branch block
    "R": "N",  # right bundle branch block
    "e": "N",  # atrial escape
    "j": "N",  # nodal (junctional) escape
    # --- S ---
    "A": "S",  # atrial premature
    "a": "S",  # aberrated atrial premature
    "J": "S",  # nodal (junctional) premature
    "S": "S",  # supraventricular premature
    # --- V ---
    "V": "V",  # premature ventricular contraction
    "E": "V",  # ventricular escape
    # --- F ---
    "F": "F",  # fusion of ventricular and normal
    # --- Q ---
    "/": "Q",  # paced
    "f": "Q",  # fusion of paced and normal
    "Q": "Q",  # unclassifiable
}

#: Symbols that appear in .atr files but are not beats.
NON_BEAT_SYMBOLS = set('[!]x()pt u`\'^|~+sT*D="@')


def symbol_to_aami(symbol: str) -> Optional[str]:
    """Return the AAMI class for a MIT-BIH symbol, or ``None`` if not a beat."""
    return SYMBOL_TO_AAMI.get(symbol)


def symbol_to_index(symbol: str) -> Optional[int]:
    """Return the integer AAMI label for a symbol, or ``None`` if not a beat."""
    cls = symbol_to_aami(symbol)
    return None if cls is None else AAMI_INDEX[cls]
