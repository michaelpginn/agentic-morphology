#!/usr/bin/env python3
"""Build an FST for Sotho (sot) verb inflection generation.

Input  format: feature tags first (each bracketed + quoted), then the lemma
               characters (each quoted), e.g. '[V]''[SG]''[1]''[PRS]''r''u''n'.
Output format: the same feature tags echoed back, then the characters of the
               inflected wordform.

Analysis of /workspace/data/sot.trn shows the inflection is a pure affixation:
the lemma is copied verbatim and a prefix (chosen by the feature combination)
is prepended -- except the non-finite V;NFIN form, which appends a suffix "ea".
So the FST simply echoes the tags, inserts the combo's affix, and identity-copies
the stem characters. All branches share the same stem-copy tail, so minimization
collapses the machine to a compact core.
"""

from collections import OrderedDict
from pyfoma import FST

TRAIN = "/workspace/data/sot.trn"
OUT = "test.foma"


def load_affixes(path):
    """Return OrderedDict: feature-token-tuple -> (prefix, suffix).

    Also returns the set of stem characters observed."""
    combos = OrderedDict()          # feats-tuple -> (prefix, suffix)
    seen = {}                       # feats-tuple -> set of (prefix, suffix) for validation
    chars = set()
    for line in open(path):
        line = line.rstrip("\n")
        if not line:
            continue
        lemma, form, feats = line.split("\t")
        toks = tuple(feats.split(";"))
        chars.update(lemma)
        # Pure prefix if the form ends with the lemma; otherwise pure suffix.
        if form.endswith(lemma):
            affix = (form[: len(form) - len(lemma)], "")
        elif form.startswith(lemma):
            affix = ("", form[len(lemma):])
        else:
            raise ValueError("Lemma not a contiguous affixation: %r" % (line,))
        seen.setdefault(toks, set()).add(affix)
        combos[toks] = affix

    for toks, variants in seen.items():
        if len(variants) != 1:
            raise ValueError("Inconsistent affix for %s: %s" % (toks, variants))
    return combos, chars


def q(sym):
    """Quote a symbol so PyFoma treats it as one atomic symbol."""
    return "'" + sym + "'"


def main():
    combos, chars = load_affixes(TRAIN)

    # Identity copy over every observed stem character: ('a'|'b'|...)*
    stem = "(" + "|".join(q(c) for c in sorted(chars)) + ")*"

    branches = []
    for toks, (prefix, suffix) in combos.items():
        tag_part = " ".join(q("[" + t + "]") for t in toks)      # echo tags (identity)
        pre_part = " ".join("'':" + q(c) for c in prefix)        # insert prefix chars
        suf_part = " ".join("'':" + q(c) for c in suffix)        # insert suffix chars
        pieces = [p for p in (tag_part, pre_part, stem, suf_part) if p]
        branches.append("(" + " ".join(pieces) + ")")

    regex = " | ".join(branches)
    fst = FST.re(regex)

    # Compact the machine (determinize + minimize) for the secondary goal.
    for m in ("determinize", "minimize"):
        if hasattr(fst, m):
            try:
                getattr(fst, m)()
            except Exception:
                pass

    with open(OUT, "w") as fh:
        fh.write(fst.to_fomastring())

    print("Wrote %s (%d feature combos, %d stem chars)"
          % (OUT, len(combos), len(chars)))
    print("states:", len(getattr(fst, "states", []) or []))


if __name__ == "__main__":
    main()
