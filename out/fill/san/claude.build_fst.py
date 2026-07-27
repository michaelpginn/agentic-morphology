#!/usr/bin/env python3
"""Build a morphological-inflection FST for Sanskrit (san) with PyFoma.

Design
------
The dev/test sets only pair *seen* lemmas with *unseen* feature bundles, so the
task is: given a lemma (whose declension behaviour is observable from its other
training forms) and a target feature bundle, produce the right wordform.

We model this as a per-lemma paradigm:
  * For every (lemma, bundle) actually attested in training we reproduce the
    gold transformation exactly.
  * For every *missing* (lemma, bundle) we predict the transformation from the
    lemma's declension class.  A lemma's class is the set of other lemmas that
    agree with it on every co-attested bundle (a strict "same paradigm" test);
    the missing bundle's ending is decided by majority vote inside that class.
    When no class-mate supplies the bundle we back off to a suffix table keyed
    by (bundle, last-two-characters) and then by (bundle, declension-bucket).

Each transformation is expressed as (delete d trailing chars of the lemma,
append string s).  The FST is built as a prefix-merged transducer: the feature
tags and the shared stem prefix are emitted as identity transitions, and only
the diverging ending is deleted/inserted.  We then minimise for compactness.

Input  symbols:  '[N]' '[DAT]' '[SG]' 'द' 'ण' '्' 'ड'   (tags first, then lemma)
Output symbols:  '[N]' '[DAT]' '[SG]' 'द' 'ण' '्' 'ड' 'ा' 'य'   (tags, then form)
"""

import collections
from pyfoma import FST
from pyfoma.fst import State

DATA = "data/san.trn"
OUT = "test.foma"


def lcp(a, b):
    i = 0
    while i < len(a) and i < len(b) and a[i] == b[i]:
        i += 1
    return i


def transform(lemma, form):
    """Return (delete_count, append_string) turning lemma into form."""
    k = lcp(lemma, form)
    return (len(lemma) - k, form[k:])


def apply_transform(lemma, t):
    d, s = t
    keep = len(lemma) - d
    if keep < 0:
        keep = 0
    return lemma[:keep] + s


def is_cons(ch):
    return "क" <= ch <= "ह"  # Devanagari KA..HA


def bucket(lemma):
    """Coarse declension bucket: merge all a-stems (consonant-final) together."""
    ch = lemma[-1]
    return "C" if is_cons(ch) else ch


def load():
    pairs = []
    with open(DATA, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            lemma, form, feats = line.split("\t")
            pairs.append((lemma, form, tuple(feats.split(";"))))
    return pairs


def build_model(pairs):
    # per-lemma observed paradigm and per-lemma POS set
    obs = collections.defaultdict(dict)          # lemma -> {bundle: transform}
    pos_of = collections.defaultdict(set)        # lemma -> {POS}
    bundles_by_pos = collections.defaultdict(set)
    for lemma, form, feats in pairs:
        obs[lemma][feats] = transform(lemma, form)
        pos = feats[0]
        pos_of[lemma].add(pos)
        bundles_by_pos[pos].add(feats)

    lemmas = list(obs)

    # back-off suffix tables
    fb_last2 = collections.defaultdict(collections.Counter)   # (bundle, last2) -> transforms
    fb_bucket = collections.defaultdict(collections.Counter)  # (bundle, bucket) -> transforms
    for lemma, form, feats in pairs:
        t = transform(lemma, form)
        fb_last2[(feats, lemma[-2:])][t] += 1
        fb_bucket[(feats, bucket(lemma))][t] += 1
    fb_bucket_maj = {k: c.most_common(1)[0][0] for k, c in fb_bucket.items()}

    def predict(l, bundle):
        # Compare l's observed paradigm against every other lemma, recording how
        # many co-attested bundles agree/disagree and that lemma's transform for
        # the target bundle.  A lemma is a "class-mate" when it disagrees on very
        # few bundles; votes are weighted by the amount of agreement so that a
        # lemma sharing 15 endings outweighs one sharing 2.
        items = obs[l].items()
        cands = []  # (agree, disagree, transform_for_bundle)
        for l2 in lemmas:
            if l2 is l:
                continue
            o2 = obs[l2]
            t2 = o2.get(bundle)
            if t2 is None:
                continue
            agree = disagree = 0
            for b, t in items:
                o = o2.get(b)
                if o is not None:
                    if o == t:
                        agree += 1
                    else:
                        disagree += 1
            cands.append((agree, disagree, t2))
        # escalate the disagreement tolerance only if the stricter set is empty
        for maxdis in (0, 1):
            votes = collections.Counter()
            for agree, disagree, t2 in cands:
                if disagree <= maxdis:
                    votes[t2] += agree + 1
            if votes:
                return votes.most_common(1)[0][0]
        # back off by last two characters (needs a little support), then bucket
        c = fb_last2.get((bundle, l[-2:]))
        if c is not None and sum(c.values()) >= 2:
            return c.most_common(1)[0][0]
        return fb_bucket_maj.get((bundle, bucket(l)))

    return obs, pos_of, bundles_by_pos, predict


def make_labels(tags, lemma, form):
    """Aligned (in, out) label tuples: identity tags + stem, then delete/insert ending."""
    labels = [(t, t) for t in tags]
    k = lcp(lemma, form)
    for i in range(k):
        labels.append((lemma[i], lemma[i]))
    for ch in lemma[k:]:
        labels.append((ch, ""))
    for ch in form[k:]:
        labels.append(("", ch))
    return labels


def build_fst(paths):
    fst = FST()
    init = fst.initialstate
    trans = {}            # (id(state), label) -> next state  (prefix sharing)
    alphabet = set()
    for labels in paths:
        cur = init
        for lab in labels:
            for sym in lab:
                if sym != "":
                    alphabet.add(sym)
            key = (id(cur), lab)
            nxt = trans.get(key)
            if nxt is None:
                nxt = State()
                fst.states.add(nxt)
                cur.add_transition(nxt, lab, 0.0)
                trans[key] = nxt
            cur = nxt
        fst.finalstates.add(cur)
        cur.finalweight = 0.0
    fst.alphabet = alphabet
    return fst


def main():
    pairs = load()
    obs, pos_of, bundles_by_pos, predict = build_model(pairs)

    paths = []
    for lemma in obs:
        applicable = set()
        for pos in pos_of[lemma]:
            applicable |= bundles_by_pos[pos]
        for bundle in applicable:
            t = obs[lemma].get(bundle)
            if t is None:
                t = predict(lemma, bundle)
            if t is None:
                continue
            form = apply_transform(lemma, t)
            tags = ["[" + f + "]" for f in bundle]
            paths.append(make_labels(tags, lemma, form))

    print(f"built {len(paths)} paths")
    fst = build_fst(paths)
    print(f"states before minimize: {len(fst.states)}")

    try:
        fst = fst.minimize()
        print(f"states after minimize:  {len(fst.states)}")
    except Exception as e:  # compactness is secondary; never sacrifice correctness
        print(f"minimize skipped: {e}")

    # sanity check: a few attested pairs must round-trip
    ok = 0
    check = pairs[:200]
    for lemma, form, feats in check:
        tags = "".join("[" + f + "]" for f in feats)
        outs = list(fst.generate(tags + lemma))
        expected = tags + form
        if expected in outs:
            ok += 1
    print(f"sanity: {ok}/{len(check)} attested pairs reproduced")

    foma = fst.to_fomastring()
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(foma)
    print(f"wrote {OUT} ({len(foma)} bytes)")


if __name__ == "__main__":
    main()
