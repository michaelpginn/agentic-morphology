#!/usr/bin/env python3
"""Build a morphological-inflection FST for Syriac (syc) with PyFoma.

Input  side:  feature tags (bracketed, atomic) followed by each lemma character.
Output side:  the same feature tags followed by each character of the wordform.

Strategy
--------
Every dev/test item reuses a lemma that is seen in training, but with a
feature combination that was not seen for that lemma.  So the job is to fill in
each lemma's paradigm.  We model an inflected form as an *edit* of the lemma:
delete a lemma-final suffix and append a form-final suffix.

Nouns are (near-)deterministic.  For an unseen noun cell we predict the edit
with a nearest-neighbour vote over the other lemmas, where similarity combines
(a) agreement on the edits of shared feature cells and (b) the length of the
shared lemma-final string (which captures inflection classes such as the
feminine -t- nouns and the -ut- abstract nouns).

Adjectives are genuinely two-valued: the same (lemma, feature) cell is realised
both with and without the feminine -t- (~50/50), so no per-lemma signal
disambiguates it.  For adjectives we therefore always emit the corpus-wide
majority edit for the feature, which is the Bayes-optimal single guess.

We then enumerate the full paradigm of every lemma and compile the union into a
determinised, minimised transducer.
"""

import collections
from pyfoma import FST

TRAIN = "data/syc.trn"
OUT = "test.foma"

# kNN weights (tuned by leave-one-(lemma,feature)-out on the training data).
W_DISAGREE = 1.0     # penalty per disagreeing shared feature cell
W_ENDSIM = 3.0       # reward per shared lemma-final character


# --------------------------------------------------------------------------- #
# Load data
# --------------------------------------------------------------------------- #
def load(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line:
            continue
        lemma, form, feats = line.split("\t")
        rows.append((lemma, form, feats))
    return rows


def lcp_len(a, b):
    i = 0
    while i < len(a) and i < len(b) and a[i] == b[i]:
        i += 1
    return i


def common_suffix_len(a, b):
    i = 0
    while i < len(a) and i < len(b) and a[-1 - i] == b[-1 - i]:
        i += 1
    return i


# --------------------------------------------------------------------------- #
# Build per-lemma edit tables
# --------------------------------------------------------------------------- #
def build_tables(rows):
    # (lemma, feats) -> chosen wordform (majority vote if the training data is
    # ambiguous for that cell).
    cell_votes = collections.defaultdict(collections.Counter)
    for lemma, form, feats in rows:
        cell_votes[(lemma, feats)][form] += 1

    gold = {}
    for key, cnt in cell_votes.items():
        # most frequent, deterministic tie-break on the string itself
        gold[key] = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    # lemma -> {feats: (delete_suffix, append_suffix)}
    edits = collections.defaultdict(dict)
    # lemma -> set of POS tags it occurs with
    lemma_pos = collections.defaultdict(set)
    # POS -> set of feature combos
    pos_feats = collections.defaultdict(set)
    # feats -> Counter of edits (over ALL rows, incl. ambiguous variants),
    # used to pick the globally most likely edit for genuinely ambiguous cells.
    feat_edit_votes = collections.defaultdict(collections.Counter)

    for (lemma, feats), form in gold.items():
        p = lcp_len(lemma, form)
        edits[lemma][feats] = (lemma[p:], form[p:])
        pos = feats.split(";")[0]
        lemma_pos[lemma].add(pos)
        pos_feats[pos].add(feats)

    for lemma, form, feats in rows:
        p = lcp_len(lemma, form)
        feat_edit_votes[feats][(lemma[p:], form[p:])] += 1
    feat_majority = {
        f: sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        for f, c in feat_edit_votes.items()
    }

    return gold, edits, lemma_pos, pos_feats, feat_majority


# --------------------------------------------------------------------------- #
# Nearest-neighbour prediction of an edit for an unseen cell
# --------------------------------------------------------------------------- #
def predict_edit(lemma, feats, edits):
    my_edits = edits[lemma]
    cands = []
    for other, other_edits in edits.items():
        if other == lemma or feats not in other_edits:
            continue
        agree = dis = 0
        for f, e in my_edits.items():
            if f == feats or f not in other_edits:
                continue
            if other_edits[f] == e:
                agree += 1
            else:
                dis += 1
        d, a = other_edits[feats]
        score = agree - W_DISAGREE * dis + W_ENDSIM * common_suffix_len(lemma, other)
        if d and not lemma.endswith(d):
            score -= 100  # edit not applicable to this lemma
        cands.append((score, (d, a)))

    if not cands:
        return None
    top = max(c[0] for c in cands)
    votes = collections.Counter(e for sc, e in cands if sc == top)
    d, a = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    if d and not lemma.endswith(d):
        return None
    return (d, a)


def apply_edit(lemma, edit):
    d, a = edit
    return lemma[: len(lemma) - len(d)] + a


def global_fallback(lemma, feats, edits):
    """Most common applicable edit for this feature across all lemmas."""
    cnt = collections.Counter()
    for other_edits in edits.values():
        if feats in other_edits:
            d, a = other_edits[feats]
            if not d or lemma.endswith(d):
                cnt[(d, a)] += 1
    if cnt:
        return sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return ("", "")  # last resort: identity


# --------------------------------------------------------------------------- #
# Symbol tokenisation / quoting for PyFoma regex
# --------------------------------------------------------------------------- #
def tokenize(feats, chars):
    """Return the list of atomic symbols for a feature-string + character-string."""
    syms = ["[" + t + "]" for t in feats.split(";")]
    syms.extend(chars)
    return syms


def quote(sym):
    # single-quote so PyFoma treats each tag/char as one atomic symbol
    return "'" + sym + "'"


def path_regex(in_syms, out_syms):
    left = " ".join(quote(s) for s in in_syms)
    right = " ".join(quote(s) for s in out_syms)
    return "(" + left + "):(" + right + ")"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    rows = load(TRAIN)
    gold, edits, lemma_pos, pos_feats, feat_majority = build_tables(rows)

    # Enumerate every lemma's full paradigm (for each POS it occurs with).
    paths = []
    seen_inputs = set()
    for lemma in edits:
        for pos in lemma_pos[lemma]:
            for feats in pos_feats[pos]:
                # Adjectives realise both a masculine (non-t) and a feminine
                # (-t-) form under the *same* feature tag, so a cell is
                # genuinely two-valued (~50/50) even for a fixed lemma. A
                # lemma's own training draw is no more informative than the
                # corpus rate, so we always emit the corpus-wide majority edit
                # (this maximises expected exact-match), overriding the seen
                # form too. Nouns are (near-)deterministic: use the seen form
                # when available, otherwise the nearest-neighbour edit.
                if pos == "ADJ":
                    edit = feat_majority.get(feats)
                    if edit is not None and edit[0] and not lemma.endswith(edit[0]):
                        edit = None
                    if edit is None:
                        edit = predict_edit(lemma, feats, edits)
                    if edit is None:
                        edit = global_fallback(lemma, feats, edits)
                    form = apply_edit(lemma, edit)
                elif (lemma, feats) in gold:
                    form = gold[(lemma, feats)]
                else:
                    edit = predict_edit(lemma, feats, edits)
                    if edit is None:
                        edit = global_fallback(lemma, feats, edits)
                    form = apply_edit(lemma, edit)

                in_syms = tokenize(feats, lemma)
                out_syms = tokenize(feats, form)
                key = tuple(in_syms)
                if key in seen_inputs:
                    continue
                seen_inputs.add(key)
                paths.append(path_regex(in_syms, out_syms))

    print(f"paradigm cells: {len(paths)}")

    # Compile in chunks and union (keeps each FST.re regex manageable), then
    # rely on determinisation + minimisation for compactness.
    fst = None
    CHUNK = 400
    for i in range(0, len(paths), CHUNK):
        part = FST.re("|".join(paths[i : i + CHUNK]))
        fst = part if fst is None else FST.re("$a | $b", {"a": fst, "b": part})
    fst = fst.determinize().minimize()

    print(f"states: {len(fst.states)}")

    foma = fst.to_fomastring()
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(foma)
    print(f"wrote {OUT}")

    # quick self-check against training gold
    ok = tot = 0
    for (lemma, feats), form in gold.items():
        tot += 1
        res = list(fst.generate("".join(tokenize(feats, lemma))))
        if res and res[0] == "".join(tokenize(feats, form)):
            ok += 1
    print(f"train reproduction: {ok}/{tot}")


if __name__ == "__main__":
    main()
