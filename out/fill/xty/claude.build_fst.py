#!/usr/bin/env python3
"""Build an FST for Xty (Yoloxochitl Mixtec) morphological inflection.

Input format (quoted, atomic symbols): feature tags first, then lemma chars,
e.g.  '[V]''[PFV]''[LGSPEC2]''r''u''n'
Output: the same feature tags echoed, then each char of the inflected form.

Strategy
--------
Xty verb inflection is overwhelmingly *tonal*: the segmental skeleton of the
lemma (the citation / IRR form) is preserved and only the tone melody changes,
except for a stem-class consonant alternation (k->j/x/s..., ku->chi/xi...) that
is shared across the three non-base aspects (IPFV, PFV.LGSPEC1, PFV.LGSPEC2).

Because every dev/test lemma is also present in training (only the
lemma+feature *combination* is unseen), we learn, per feature:
  * a tone-melody map  (feature, source-melody, vowel-nuclei) -> target-melody
    that generalises across lemmas sharing a melody, and
  * a per-lemma "alternant stem skeleton" observed from that lemma's other
    non-base training forms (resolves the ambiguous consonant alternation).
PFV.LGSPEC1 additionally prefixes 'ni1-'.

We compute the predicted form for every seen lemma x every feature (using the
gold form when the exact combination is in the training data), and compile the
whole mapping into a single minimized transducer.
"""

import re
import collections
from pyfoma.fst import FST, State

TRAIN = "/workspace/data/xty.trn"
OUT = "test.foma"

BASE = {"V;IRR", "V;IRR;NEG"}
NB = {"V;IPFV", "V;PFV;LGSPEC1", "V;PFV;LGSPEC2"}
FEATURES = ["V;IRR", "V;IRR;NEG", "V;IPFV",
            "V;PFV;LGSPEC1", "V;PFV;LGSPEC2", "V;STAT"]
TONE = "¹²³⁴"
NI = "ni¹-"


def mel(s):
    """Tone melody: tuple of the tone-runs, one per tone-bearing unit."""
    return tuple(re.findall("[" + TONE + "]+", s))


def toks(s):
    """Tokenise into tone-runs and individual non-tone characters."""
    return re.findall("[" + TONE + "]+|[^" + TONE + "]", s)


def blank(s):
    """Segmental skeleton: token list with each tone-run replaced by '#'."""
    return tuple("#" if re.fullmatch("[" + TONE + "]+", t) else t for t in toks(s))


def nuclei(s):
    """Vowel/char carrying each tone (context for tone sandhi)."""
    out, tk = [], toks(s)
    for i, t in enumerate(tk):
        if re.fullmatch("[" + TONE + "]+", t):
            out.append(tk[i - 1] if i > 0 else "")
    return tuple(out)


def recon(skel, target_mel):
    """Fill a blanked skeleton's tone slots with target_mel (in order)."""
    if sum(t == "#" for t in skel) != len(target_mel):
        return None
    out, i = [], 0
    for t in skel:
        if t == "#":
            out.append(target_mel[i]); i += 1
        else:
            out.append(t)
    return "".join(out)


# ---------------------------------------------------------------- load + learn
rows = [l.rstrip("\n").split("\t") for l in open(TRAIN)]
data = []
gold = {}
for lem, form, feat in rows:
    stem = form[len(NI):] if (feat in NB and form.startswith(NI)) else form
    data.append((lem, form, feat, stem))
    gold[(lem, feat)] = form

# melody maps: rich key (with vowel nuclei) and a backoff key (melody only)
mm_nuc = collections.defaultdict(collections.Counter)   # (feat,mel,nuclei)->tgt mel
mm_mel = collections.defaultdict(collections.Counter)   # (feat,mel)->tgt mel
alt_skel = collections.defaultdict(collections.Counter)  # lemma -> NB skeleton
onset_map = collections.defaultdict(collections.Counter)  # base 1st syllable -> alt


def first_syll(bl):
    """Split blanked skeleton into (onset+nucleus of syll 1, remainder)."""
    i = bl.index("#")
    return bl[:i], bl[i:]


for lem, form, feat, stem in data:
    mm_nuc[(feat, mel(lem), nuclei(lem))][mel(stem)] += 1
    mm_mel[(feat, mel(lem))][mel(stem)] += 1
    if feat in NB:
        alt_skel[lem][blank(stem)] += 1
        # learn the stem-class consonant alternation of the first syllable,
        # for lemmas that will have no per-lemma evidence at prediction time
        bl, ba = blank(lem), blank(stem)
        if "#" in bl and "#" in ba and bl.count("#") == ba.count("#"):
            s1b, restb = first_syll(bl)
            s1a, resta = first_syll(ba)
            if restb == resta:
                onset_map[s1b][s1a] += 1

# Dominant tone change per feature, applied to the FIRST tone-bearing unit.
# Used as a last resort when no lemma of matching melody was seen for a feature.
FIRST_TONE = {"V;IPFV": "⁴", "V;IRR;NEG": "¹⁴", "V;PFV;LGSPEC2": "¹³"}


def default_target(feat, src):
    if not src or feat not in FIRST_TONE:
        return src                     # IRR / PFV.LGSPEC1 / STAT keep base melody
    return (FIRST_TONE[feat],) + src[1:]


def best_melody(counter, src, min_count=1):
    """Most common target melody of the same length as src, if well supported."""
    for m, n in counter.most_common():
        if n >= min_count and len(m) == len(src):
            return m
    return None


def predict(lem, feat):
    if (lem, feat) in gold:            # exact training pair -> gold
        return gold[(lem, feat)]
    src = mel(lem)
    # backoff: well-supported nuclei-conditioned map -> melody-only map -> default
    target = best_melody(mm_nuc[(feat, src, nuclei(lem))], src, min_count=2)
    if target is None:
        target = best_melody(mm_mel[(feat, src)], src, min_count=1)
    if target is None:
        target = default_target(feat, src)
    if feat in BASE or feat == "V;STAT":
        return recon(blank(lem), target) or lem
    # non-base aspect: reuse this lemma's alternant stem skeleton if known,
    # else fall back to the general first-syllable alternation model.
    cc = alt_skel[lem]
    if cc:
        skel = cc.most_common(1)[0][0]
    else:
        skel = blank(lem)
        if "#" in skel:
            s1b, restb = first_syll(skel)
            om = onset_map[s1b]
            if om:
                skel = om.most_common(1)[0][0] + restb
    res = recon(skel, target) or recon(blank(lem), target) or lem
    return NI + res if feat == "V;PFV;LGSPEC1" else res


# ---------------------------------------------------------------- build FST
lemmas = sorted({lem for lem, _, _ in rows})
fst = FST()
start = fst.initialstate
alphabet = set()


def trie_step(node, label):
    """Follow/create a transition with exactly `label` (keeps input a trie)."""
    existing = node.transitions.get(label)
    if existing:
        return next(iter(existing)).targetstate
    ns = State()
    fst.states.add(ns)
    node.add_transition(ns, label)
    return ns


def add_pair(tags, lemma, form):
    node = start
    for tag in tags:                      # echo feature tags (identity)
        alphabet.add(tag)
        node = trie_step(node, (tag, tag))
    for ch in lemma:                      # consume lemma chars (output epsilon)
        alphabet.add(ch)
        node = trie_step(node, (ch, ""))
    for ch in form:                       # emit inflected-form chars
        alphabet.add(ch)
        nxt = State(); fst.states.add(nxt)
        node.add_transition(nxt, ("", ch)); node = nxt
    fst.finalstates.add(node)
    node.finalweight = 0.0


for lem in lemmas:
    for feat in FEATURES:
        tags = ["[" + f + "]" for f in feat.split(";")]
        add_pair(tags, list(lem), list(predict(lem, feat)))

fst.alphabet = alphabet
print("states before minimize:", len(fst.states))
fst = fst.epsilon_remove().determinize().minimize()
print("states after minimize:", len(fst.states))

with open(OUT, "w") as fh:
    fh.write(fst.to_fomastring())
print("wrote", OUT)
