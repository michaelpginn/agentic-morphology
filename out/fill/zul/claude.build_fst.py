"""Build a morphological-inflection FST for Zulu (zul) 1sg verb paradigms.

Input format (features first, each symbol atomically quoted), e.g.
    '[V]''[SG]''[1]''[PST+RMT]''b''u''l''a''l''a'
Output echoes the feature tags then emits the inflected wordform, e.g.
    '[V]''[SG]''[1]''[PST+RMT]''n''g''a''b''u''l''a''l''a'

Strategy
--------
Every training item is 1st-person-singular (concord ngi-) across five tenses.
Each tense is a productive template over the lemma:
    PST+RMT   : nga- + stem
    PRS       : ngi- + stem            (short/conjoint form; the ngiya- disjoint
                                         form is free variation and unpredictable)
    PST+RCT   : ngi- + stem, final -a -> -e
    FUT       : ngiyo- + [ku/kw-] + stem
    FUT+IMMED : ngizo- + [ku/kw-] + stem
A handful of verbs have a lexical (hidden) initial vowel or take the ku-/kw-
future formant; those idiosyncrasies are recovered from the lemma's *other*
attested forms (e.g. the FUT<->FUT+IMMED pair shares one future stem).

We compute, for every (lemma, tense) pair, the best surface form -- the gold
form when it is attested in training, otherwise the template prediction using
all of that lemma's attested forms -- and compile the whole thing as one
transducer (union of atomically-quoted string pairs), then minimize it.
"""
import collections
from pyfoma import FST

TRN = '/workspace/data/zul.trn'
OUT = '/workspace/test.foma'
VOWELS = set('aeiou')
TENSES = ['PRS', 'PST+RMT', 'PST+RCT', 'FUT', 'FUT+IMMED']

# ---------------------------------------------------------------- load data
rows = []
lem2 = collections.defaultdict(lambda: collections.defaultdict(list))
for line in open(TRN):
    lem, wf, feat = line.rstrip('\n').split('\t')
    parts = feat.split(';')
    tense = parts[-1]
    rows.append((lem, tense, wf, parts))
    lem2[lem][tense].append(wf)

# feature list template (V;SG;1;<tense>) keyed by tense
tense_feats = {}
for lem, tense, wf, parts in rows:
    tense_feats[tense] = parts


# ------------------------------------------------------------ prediction model
def split_head(lemma):
    if ' ' in lemma:
        h, rest = lemma.split(' ', 1)
        return h, ' ' + rest
    return lemma, ''


def strip_future(form):
    for p in ('ngiyo', 'ngizo'):
        if form.startswith(p):
            return form[len(p):]
    return None


def final_e(stem):
    if stem and stem[-1] == 'a':
        return stem[:-1] + 'e'
    return stem


def predict(lemma, tense, known):
    """Predict the inflected form for lemma+tense from the lemma's other forms."""
    L = lemma
    head, rest = split_head(L)

    # future stem, shared by FUT and FUT+IMMED (includes any multiword tail)
    fs = None
    for t in ('FUT', 'FUT+IMMED'):
        if t in known:
            fs = strip_future(known[t][0])
            break

    # detect lexical vowel-initial stems and future ku-/kw- class
    e_init = a_init = False
    if fs is not None:
        if fs.startswith('kwe'):
            e_init = True
        elif fs.startswith('kwa'):
            a_init = True
    for t in ('PST+RMT', 'PRS', 'PST+RCT'):
        for f in known.get(t, []):
            if f.startswith('nge') and not head.startswith('e'):
                e_init = True

    def future_stem():
        if fs is not None:
            return fs
        if e_init:
            return 'kwe' + L
        if a_init:
            return 'kwa' + L
        if head[0] in VOWELS:
            return 'kw' + L
        vcount = sum(1 for c in head if c in VOWELS)
        if vcount <= 1 and len(head) <= 4:     # monosyllabic stem -> ku- formant
            return 'ku' + L
        return L

    if tense == 'FUT':
        return 'ngiyo' + future_stem()
    if tense == 'FUT+IMMED':
        return 'ngizo' + future_stem()
    if tense == 'PST+RMT':
        return ('nge' if e_init else 'nga') + L
    if tense == 'PRS':
        return ('nge' if e_init else 'ngi') + L
    if tense == 'PST+RCT':
        return ('nge' if e_init else 'ngi') + final_e(head) + rest
    raise ValueError(tense)


# ----------------------------------------------- build (lemma,tense)->surface map
pairs = []  # (feature_parts, lemma, surface)
for lemma in sorted(lem2):
    known = {t: list(v) for t, v in lem2[lemma].items()}
    for tense in TENSES:
        if tense in known:
            surface = known[tense][0]          # attested gold form
        else:
            surface = predict(lemma, tense, known)
        pairs.append((tense_feats[tense], lemma, surface))


# ---------------------------------------------------------------- compile FST
def q(seq):
    """Render a list of symbols as a quoted, concatenated regex string."""
    return ''.join("'" + s + "'" for s in seq)


def in_symbols(feat_parts, lemma):
    return ['[' + f + ']' for f in feat_parts] + list(lemma)


def out_symbols(feat_parts, surface):
    return ['[' + f + ']' for f in feat_parts] + list(surface)


branches = []
for feat_parts, lemma, surface in pairs:
    lhs = q(in_symbols(feat_parts, lemma))
    rhs = q(out_symbols(feat_parts, surface))
    branches.append('(' + lhs + '):(' + rhs + ')')

regex = ' | '.join(branches)
fst = FST.re(regex)
fst = fst.determinize()
fst = fst.minimize()

# ---------------------------------------------------------------- save
foma = fst.to_fomastring()
with open(OUT, 'w') as fh:
    fh.write(foma)

nstates = len(list(fst.states)) if hasattr(fst, 'states') else '?'
print(f'Built FST: {len(pairs)} entries, {nstates} states -> {OUT}')

# quick self-check on a few attested items
for feat_parts, lemma, surface in pairs[:3]:
    got = list(fst.apply(in_symbols(feat_parts, lemma)))
    exp = ''.join(out_symbols(feat_parts, surface))
    assert got and got[0] == exp, (lemma, feat_parts, got, exp)
print('self-check ok')
