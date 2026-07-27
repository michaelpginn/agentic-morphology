"""Build a Swahili verb inflection FST from /workspace/data/swa.trn using PyFoma.

The training data is fully regular: every wordform is
    <subject-prefix + TAM-marker> + <lemma verbatim>
and the prefix is uniquely determined by the semicolon-separated feature list.
So the FST simply:
  1. reads the bracketed, quoted feature tags and echoes them back,
  2. inserts the prefix characters determined by that exact tag sequence,
  3. copies the lemma characters through unchanged.

Input  format:  '[V]''[PRF]'...'[PST]''r''u''n'   (features first, then lemma chars)
Output format:  '[V]''[PRF]'...'[PST]''a''m''e''r''u''n'  (tags echoed, then wordform chars)
Each feature tag and each character is a single atomic symbol (PyFoma quoting).
"""

from pyfoma import FST

TRN = "/workspace/data/swa.trn"
OUT = "test.foma"


def load_rows(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip():
                continue
            lemma, wordform, feats = line.split("\t")
            feats = feats.rstrip("\r").split(";")
            rows.append((lemma, wordform, feats))
    return rows


def main():
    rows = load_rows(TRN)

    # Each unique feature-tag sequence maps to exactly one prefix (verified).
    combo_prefix = {}
    alphabet = set()
    for lemma, wordform, feats in rows:
        prefix = wordform[: len(wordform) - len(lemma)]
        key = tuple(feats)
        if key in combo_prefix:
            assert combo_prefix[key] == prefix, (key, prefix, combo_prefix[key])
        else:
            combo_prefix[key] = prefix
        alphabet.update(lemma)
        alphabet.update(wordform)

    # Build one regex branch per feature combination:
    #   echo each feature tag as identity, then insert the prefix characters.
    branches = []
    for feats, prefix in sorted(combo_prefix.items()):
        tags = " ".join("'[%s]'" % f for f in feats)          # identity on tags
        ins = " ".join("'':'%s'" % c for c in prefix)          # insert prefix chars
        branches.append("(%s %s)" % (tags, ins))

    header = "( " + " | ".join(branches) + " )"

    # Copy the lemma characters through unchanged (identity over the alphabet).
    stem = "(" + " | ".join("'%s'" % c for c in sorted(alphabet)) + ")*"

    regex = header + " " + stem
    fst = FST.re(regex)

    # Compact the machine: determinize + minimize.
    fst = fst.determinize()
    fst = fst.minimize()
    print("states:", len(fst.states), "arcs:", fst.arccount())

    fomastring = fst.to_fomastring()
    with open(OUT, "w") as fh:
        fh.write(fomastring)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
