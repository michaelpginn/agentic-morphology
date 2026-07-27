#!/usr/bin/env python3
"""Build a morphological inflection FST for Otomi (ote) using PyFoma.

Strategy
--------
The task only requires generalization to unseen *lemma+feature* combinations
(every test lemma is seen in training).  Otomi verb inflection decomposes as

    inflected_form  =  person/TAM proclitic (a function of the feature set)
                       + stem (a function of the lemma, with a lexically
                         idiosyncratic initial-consonant *mutation* in some cells)

The proclitic is a deterministic function of the feature set.  The stem is the
lemma's normalized shape, except that certain (feature-cell, lemma) pairs take a
mutated stem.  Whether a given cell mutates is lexical, so we *memorize* every
observed (lemma, cell) -> stem, and for cells we have never seen for a lemma we
*predict* the stem from the lemma's other observed cells using a data-driven
per-cell mutation-correlation model.

We then bake the full 2028-lemma x 18-cell table (observed = gold, unseen =
predicted) into a single FST.  For compactness the lemma is character-aligned to
its stem so that shared orthographic material collapses under minimization.

Input  side (upper): [V][ASP]... quoted feature tags, then quoted lemma chars.
Output side (lower): the same feature tags, then quoted chars of the inflected
form.  Multichar feature tags are atomic symbols; every other symbol is a single
Unicode codepoint.
"""

import collections
from pyfoma.fst import FST

TRAIN = "data/ote.trn"
OUT = "test.foma"


# --------------------------------------------------------------------------
# 1. Load data
# --------------------------------------------------------------------------
def load():
    rows = []
    with open(TRAIN, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            lemma, inflected, feats = line.split("\t")
            rows.append((lemma, inflected, feats))
    return rows


def split_form(inflected):
    """Split an inflected form into (proclitic_with_space, stem)."""
    if " " in inflected:
        pre, stem = inflected.split(" ", 1)
        return pre + " ", stem
    return "", inflected


# --------------------------------------------------------------------------
# 2. Aggregate observations
# --------------------------------------------------------------------------
def build_tables(rows):
    # per lemma: cell -> stem (majority when a cell is ambiguous)
    stem_counts = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    form_counts = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    prefix_counts = collections.defaultdict(collections.Counter)
    for lemma, inflected, feats in rows:
        pre, stem = split_form(inflected)
        stem_counts[lemma][feats][stem] += 1
        form_counts[lemma][feats][inflected] += 1
        prefix_counts[feats][pre] += 1

    # deterministic proclitic per cell
    prefix = {feats: c.most_common(1)[0][0] for feats, c in prefix_counts.items()}

    # observed stem per (lemma, cell): most common (used by the predictor)
    observed = collections.defaultdict(dict)
    # observed full form per (lemma, cell): most common (used verbatim in output)
    observed_form = collections.defaultdict(dict)
    for lemma, cells in stem_counts.items():
        for feats, c in cells.items():
            observed[lemma][feats] = c.most_common(1)[0][0]
    for lemma, cells in form_counts.items():
        for feats, c in cells.items():
            observed_form[lemma][feats] = c.most_common(1)[0][0]
    return observed, observed_form, prefix


# --------------------------------------------------------------------------
# 3. Mutation-correlation predictor for unseen cells
# --------------------------------------------------------------------------
def build_predictor(observed):
    """Return predict(lemma_cells, cell) -> stem for an unseen cell.

    For each lemma we take the most frequent stem as the 'base'.  A cell is
    'mutated' if its stem differs from the base.  We learn, over all lemmas,
    P(cell F mutated | cell G mutated?) so that for an unseen cell we can vote
    (in log-odds) from the lemma's observed cells whether it should mutate.
    """
    # base stem per lemma
    base = {}
    for lemma, cells in observed.items():
        cnt = collections.Counter(cells.values())
        base[lemma] = cnt.most_common(1)[0][0]

    # pairwise co-mutation counts: joint[(F,G)][bit_G][bit_F]
    joint = collections.defaultdict(lambda: [[0, 0], [0, 0]])
    for lemma, cells in observed.items():
        b = base[lemma]
        bits = {f: (0 if s == b else 1) for f, s in cells.items()}
        for f in bits:
            for g in bits:
                if f == g:
                    continue
                joint[(f, g)][bits[g]][bits[f]] += 1

    def p_mut(f, g, bg):
        """P(cell f is mutated | cell g has mutation-bit bg), None if too sparse."""
        tab = joint[(f, g)][bg]
        n = tab[0] + tab[1]
        if n < 5:
            return None
        return (tab[1] + 0.5) / (n + 1)

    def predict(cells, cell):
        cnt = collections.Counter(cells.values())
        b = cnt.most_common(1)[0][0]
        mutants = [s for s in cells.values() if s != b]
        if not mutants:
            return b  # lemma never observed mutating -> cannot produce a mutant

        bits = {f: (0 if s == b else 1) for f, s in cells.items()}
        # Pick the observed cell most *discriminative* for the target cell, i.e. the
        # one whose mutation status best separates target-mutated from target-base.
        # Cells in the same mutation-group co-vary almost perfectly, so this single
        # best predictor decides the target far more reliably than a global vote.
        best_g, best_sep = None, -1.0
        for g in bits:
            p1, p0 = p_mut(cell, g, 1), p_mut(cell, g, 0)
            if p1 is None or p0 is None:
                continue
            sep = abs(p1 - p0)
            if sep > best_sep:
                best_sep, best_g = sep, g
        mutate = best_g is not None and p_mut(cell, best_g, bits[best_g]) >= 0.5
        if not mutate:
            return b
        # choose which mutant string: from the most-correlated observed mutated cell
        best, best_w = None, -1.0
        for g, s in cells.items():
            if s == b:
                continue
            w = p_mut(cell, g, 1)
            w = 0.5 if w is None else w
            if w > best_w:
                best_w, best = w, s
        return best if best is not None else b

    return predict


# --------------------------------------------------------------------------
# 4. Build the full (lemma, cell) -> inflected table
# --------------------------------------------------------------------------
def full_table(observed, observed_form, prefix, predict):
    cells = sorted(prefix)  # all 18 feature sets
    table = {}  # (lemma, cell) -> inflected
    for lemma, seen in observed.items():
        forms = observed_form[lemma]
        for cell in cells:
            if cell in forms:
                table[(lemma, cell)] = forms[cell]          # observed: verbatim gold
            else:
                table[(lemma, cell)] = prefix[cell] + predict(seen, cell)  # unseen: reconstruct
    return table, cells


# --------------------------------------------------------------------------
# 5. Assemble the FST via a character-aligned dictionary transducer
# --------------------------------------------------------------------------
def align(a, b):
    """Minimal-edit alignment of strings a,b -> list of (in_sym, out_sym)."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    i, j, out = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if a[i - 1] == b[j - 1] else 1):
            out.append((a[i - 1], b[j - 1])); i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            out.append((a[i - 1], "")); i -= 1
        else:
            out.append(("", b[j - 1])); j -= 1
    out.reverse()
    return out


def tags_of(cell):
    return ["[" + f + "]" for f in cell.split(";")]


def build_fst(table):
    trans = collections.defaultdict(dict)
    finals = {}
    nid = [1]

    def new_state():
        s = nid[0]; nid[0] += 1; return s

    def add(cur, insym, outsym):
        lab = insym + "|" + outsym
        d = trans[cur].get(lab)
        if d is None:
            t = new_state(); trans[cur][lab] = [t]; return t
        return d[0]

    root = 0
    for (lemma, cell), inflected in table.items():
        pre, stem = split_form(inflected)
        cur = root
        for t in tags_of(cell):          # feature tags: identity (shared prefix trie)
            cur = add(cur, t, t)
        for ch in pre:                   # proclitic: inserted (shared per cell)
            cur = add(cur, "", ch)
        for ins, outs in align(lemma, stem):  # lemma <-> stem, aligned for sharing
            cur = add(cur, ins, outs)
        finals[cur] = 0.0

    syms = set()
    for arcs in trans.values():
        for lab in arcs:
            a, b = lab.split("|", 1)
            if a:
                syms.add(a)
            if b:
                syms.add(b)
    d = {
        "transitions": {str(k): v for k, v in trans.items()},
        "alphabet": {s: i for i, s in enumerate(sorted(syms))},
        "finals": {str(k): v for k, v in finals.items()},
    }
    fst = FST.fromdict(d)
    return fst.epsilon_remove().determinize_as_dfa().minimize()


# --------------------------------------------------------------------------
def main():
    rows = load()
    observed, observed_form, prefix = build_tables(rows)
    predict = build_predictor(observed)
    table, cells = full_table(observed, observed_form, prefix, predict)
    print("lemmas=%d cells=%d entries=%d" % (len(observed), len(cells), len(table)))

    fst = build_fst(table)
    print("FST states:", len(fst.states))

    # sanity checks against a few training items
    ok = 0
    checks = rows[:200]
    for lemma, inflected, feats in checks:
        inp = "".join(tags_of(feats)) + lemma
        want = "".join(tags_of(feats)) + inflected
        got = set(fst.generate(inp))
        if want in got:
            ok += 1
    print("sanity (subset of train): %d/%d exact" % (ok, len(checks)))

    fomastring = fst.to_fomastring()
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(fomastring)
    print("wrote %s (%d bytes)" % (OUT, len(fomastring)))


if __name__ == "__main__":
    main()
