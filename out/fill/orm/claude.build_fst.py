#!/usr/bin/env python3
"""Build a morphological-inflection FST for Oromo (orm) verbs with PyFoma.

Input  : quoted feature tags (each ';'-separated feature wrapped in [ ]) followed
         by the quoted characters of the LEMMA, e.g.  [V][PL][3][PST]d h a n d h a m
Output : the same feature tags echoed, followed by the quoted characters of the
         inflected WORDFORM, e.g.  [V][PL][3][PST]d h a n d h a m t a n i i

Strategy
--------
Oromo verb inflection here is highly regular:

* PST / FUT : stem == lemma; the person/number/gender suffix is fully determined
              by the feature cell; FUT additionally prefixes "ni ".
* PRS       : lemma + progressive linker + " jir" + agreement suffix, where the
              linker is a *lexical* per-lemma property ("chaa" for one verb class,
              "aa" otherwise).  We learn the class per lemma from the training PRS
              cells; because the class is constant across cells it generalises to
              unseen lemma+feature combinations.
* NFIN      : consonant-final -> +uu, "chaa"-class -> +chuu, vowel-final -> bare.

The FST is built as a union of one linear path per (lemma, paradigm-cell).  Every
input string is unique, so the transducer is functional (exactly one output per
input).  It is then determinized/minimized for compactness.
"""

import collections
from pyfoma.fst import FST

TRAIN = "/workspace/data/orm.trn"
OUT = "test.foma"
VOWELS = "aeiou"

# ---------------------------------------------------------------------------
# 1. Learn the per-lemma progressive linker (PRS verb class) from training data
# ---------------------------------------------------------------------------
lemmas = []
seen = set()
prs_link = collections.defaultdict(collections.Counter)
for line in open(TRAIN):
    line = line.rstrip("\n")
    if not line:
        continue
    lem, form, feat = line.split("\t")
    if lem not in seen:
        seen.add(lem)
        lemmas.append(lem)
    if "PRS" in feat:
        stem_link = form.split(" jir")[0]          # lemma + linker
        assert stem_link.startswith(lem)
        prs_link[lem][stem_link[len(lem):]] += 1

# majority linker per lemma ("aa" or "chaa"); default "aa" if unseen
LINKER = {lem: prs_link[lem].most_common(1)[0][0] if prs_link[lem] else "aa"
          for lem in lemmas}
CHASET = {lem for lem, lk in LINKER.items() if lk == "chaa"}

# ---------------------------------------------------------------------------
# 2. Affix tables and the full paradigm (22 cells)
# ---------------------------------------------------------------------------
PST = {"SG1": "dhee", "SG2": "ttee", "M3": "tee", "F3": "ttee",
       "PL1": "nee", "PL2": "ttanii", "PL3": "tanii"}
FUT = {"SG1": "dhaa", "SG2": "ttaa", "M3": "taa", "F3": "ttii",
       "PL1": "nnaa", "PL2": "ttuu", "PL3": "tanii"}
PRS = {"SG1": "aa", "SG2": "taa", "M3": "aa", "F3": "tii",
       "PL1": "aa", "PL2": "tuu", "PL3": "anii"}

# (feature-string, slot-key); feature-string is split on ';' to make [tag] symbols
CELLS = [("V;NFIN", "NFIN")]
for t in ("PST", "PRS", "FUT"):
    CELLS += [
        ("V;SG;1;" + t, "SG1"), ("V;SG;2;" + t, "SG2"),
        ("V;PL;1;" + t, "PL1"), ("V;PL;2;" + t, "PL2"),
        ("V;PL;3;" + t, "PL3"),
        ("V;MASC;SG;3;" + t, "M3"), ("V;FEM;SG;3;" + t, "F3"),
    ]


def inflect(lem, feat, slot):
    """Return the predicted inflected wordform (string) for one paradigm cell."""
    if feat == "V;NFIN":
        if lem in CHASET:
            return lem + "chuu"
        if lem and lem[-1] in VOWELS:
            return lem
        return lem + "uu"
    if "PST" in feat:
        return lem + PST[slot]
    if "FUT" in feat:
        return "ni " + lem + FUT[slot]
    # PRS
    return lem + LINKER.get(lem, "aa") + " jir" + PRS[slot]


# ---------------------------------------------------------------------------
# 3. Build the (input-symbols, output-symbols) pairs
# ---------------------------------------------------------------------------
def tags(feat):
    return ["[" + tok + "]" for tok in feat.split(";")]


# every character that can appear inside a lemma / wordform
LEMMA_CHARS = sorted(set("".join(lemmas)))

# pairs used both for the explicit (PRS/NFIN) cells and for full verification
pairs = []            # (in_syms, out_syms) for ALL cells (used to verify)
for lem in lemmas:
    for feat, slot in CELLS:
        tg = tags(feat)
        pairs.append((tg + list(lem), tg + list(inflect(lem, feat, slot))))

# ---------------------------------------------------------------------------
# 4. Assemble the FST and minimize
# ---------------------------------------------------------------------------
alphabet = set(LEMMA_CHARS)
fst = FST()                       # single initial state, no final states yet
fst.finalstates = set()
init = fst.initialstate
NewState = type(init)


def emit_chain(cur, syms):
    """Append identity/insert transitions for a list of (in, out) tuples."""
    for isym, osym in syms:
        alphabet.add(isym)
        alphabet.add(osym)
        nxt = None
        for l, t in cur.all_transitions():
            if l == (isym, osym):
                nxt = t.targetstate
                break
        if nxt is None:
            nxt = NewState()
            fst.states.add(nxt)
            cur.add_transition(nxt, (isym, osym), 0.0)
        cur = nxt
    return cur


def add_final(state):
    state.finalweight = 0.0
    fst.finalstates.add(state)


# -- Regular cells (PST/FUT): tags -> [insert "ni "] -> copy-any-lemma -> suffix
# These are fully productive: stem == lemma, suffix fixed by the cell.
for feat, slot in CELLS:
    if feat == "V;NFIN" or "PRS" in feat:
        continue
    tg = tags(feat)
    node = emit_chain(init, [(x, x) for x in tg])          # echo feature tags
    if "FUT" in feat:
        node = emit_chain(node, [("", c) for c in "ni "])  # future prefix
    copy = NewState()                                       # copy-any-lemma loop
    fst.states.add(copy)
    node.add_transition(copy, ("", ""), 0.0)
    for c in LEMMA_CHARS:
        copy.add_transition(copy, (c, c), 0.0)
    suf = FUT[slot] if "FUT" in feat else PST[slot]
    end = emit_chain(copy, [("", c) for c in suf])
    add_final(end)

# -- Lexical cells (PRS, NFIN): explicit per-lemma paths (carry the cha-class)
for lem in lemmas:
    for feat, slot in CELLS:
        if not (feat == "V;NFIN" or "PRS" in feat):
            continue
        tg = tags(feat)
        in_syms = tg + list(lem)
        out_syms = tg + list(inflect(lem, feat, slot))
        n = max(len(in_syms), len(out_syms))
        chain = [(in_syms[i] if i < len(in_syms) else "",
                  out_syms[i] if i < len(out_syms) else "") for i in range(n)]
        add_final(emit_chain(init, chain))

alphabet.discard("")
fst.alphabet = set(alphabet)

print("raw states:", len(fst.states))

# Compact it.  Verify correctness is preserved before trusting the result.
def check(machine, sample):
    ok = 0
    for in_syms, out_syms in sample:
        want = "".join(out_syms)
        got = list(machine.generate(in_syms))   # pass symbol list directly
        if got and got[0] == want and len(set(got)) == 1:
            ok += 1
    return ok

sample = pairs
compact = fst
try:
    m = fst.epsilon_remove().determinize().minimize()
    if check(m, sample) == len(sample):
        compact = m
        print("minimized states:", len(compact.states))
    else:
        print("minimization changed behaviour; keeping raw FST")
except Exception as e:
    print("minimization failed (%s); keeping raw FST" % e)

assert check(compact, sample) == len(sample), "FST does not reproduce predictions"
print("final states:", len(compact.states))

# ---------------------------------------------------------------------------
# 5. Save
# ---------------------------------------------------------------------------
foma = compact.to_fomastring()
with open(OUT, "w") as fh:
    fh.write(foma)
print("wrote", OUT, "(%d chars)" % len(foma))
print("cha-class lemmas (%d):" % len(CHASET), sorted(CHASET))
