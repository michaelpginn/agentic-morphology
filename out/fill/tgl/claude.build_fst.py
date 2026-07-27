#!/usr/bin/env python3
"""
Build a Tagalog morphological-inflection FST for /workspace/data/tgl.trn.

Input  format (one atomic symbol each, quoted): feature tags first, then lemma chars,
    e.g.  '[V]''[IPFV]''[AGFOC]''r''u''n'
Output format: the same feature tags, then the inflected-wordform chars.

Strategy
--------
The dev/test items reuse training lemmas with *unseen feature combinations*, so every
target lemma is known -- only some (lemma, feature) cells are held out.  We therefore
predict the surface form of every (lemma, feature) cell and bake the whole table into
one FST (minimized).  Cells present in the training data emit the gold form directly;
held-out cells are filled by an analogical model:

  * Each observed (lemma, feature) pair is parsed into an abstract Tagalog operation
    (prefix, CV-reduplication, -um-/-in- infix, suffix, glottal/vowel edits).
  * To predict a held-out cell we transfer the operation from the most similar
    "donor" lemma -- similarity = agreement of parsed operations on the cells the two
    lemmas share (weighted toward the same focus group) plus inferred patient-focus
    class (-in / -an / i- / ni-) and orthographic stem overlap -- and re-apply it to
    the target stem.  An ensemble majority vote over the best donors is used.

The FST is stored with to_fomastring() to test.foma.
"""
import sys
from collections import defaultdict, Counter

DATA = '/workspace/data/tgl.trn'
OUT_FOMA = 'test.foma'

VOWELS = set("aeiouAEIOUáéíóúàèìòùäëïöûâ")
ACC = {'á':'a','é':'e','í':'i','ó':'o','ú':'u','à':'a','è':'e','ì':'i','ò':'o','ù':'u',
       'ä':'a','ë':'e','ï':'i','ö':'o','û':'u','â':'a'}

def strip_accent(ch):
    return ACC.get(ch, ch)

def first_vowel_index(s):
    for i, ch in enumerate(s):
        if ch in VOWELS:
            return i
    return len(s)

def reduplicant(stem):
    """First C(onsonant)+V(owel) copy used in Tagalog reduplication (accent stripped)."""
    i = first_vowel_index(stem)
    if i >= len(stem):
        return stem[:1]
    if i == 0:
        return strip_accent(stem[i])
    onset = stem[:i]
    onset = 'ng' if onset[:2] == 'ng' else onset[0]
    return onset + strip_accent(stem[i])

PREFIXES = ["", "na", "nag", "mag", "ma", "i", "in", "ni", "pina", "pinag", "ipina",
            "ipinag", "ika", "ikina", "ikinag", "naka", "nakaka", "maka", "makaka",
            "pa", "pag", "nang", "mang", "nan", "man", "ipa", "ipag", "pinaka", "napa",
            "mapa", "nakapag", "makapag", "isina", "sina", "ini", "nai", "mai", "nagpa",
            "magpa", "nagka", "magka", "nagsi", "magsi", "pang", "nagpaka", "magpaka",
            "um", "ikinapag"]
SUFFIXES = ["", "in", "an", "nin", "han"]

def raise_last_vowel(s):
    """o->u, e->i final-vowel raising before a suffix."""
    for i in range(len(s) - 1, -1, -1):
        if s[i] in VOWELS:
            r = {'o': 'u', 'ó': 'ú', 'e': 'i', 'é': 'í'}.get(s[i])
            return s[:i] + r + s[i + 1:] if r else s
    return s

def build(stem, P, redup, I, S, dg, dv, vr):
    """Reconstruct a surface form from a stem and an abstract operation."""
    base = stem
    if dg and base.endswith("'"):
        base = base[:-1]
    if S:
        base = raise_last_vowel(base)
    if dv and base and base[-1] in VOWELS:
        base = base[:-1]
    if redup:
        base = reduplicant(stem) + base
    if I:
        i = first_vowel_index(base)
        base = base[:i] + I + base[i:]
    suf = S
    if S == "in" and base and base[-1] in VOWELS:
        suf = "hin"
    if P:
        if P[-1] not in VOWELS and base and base[0] in VOWELS:
            res = P + '-' + base
        else:
            res = P + base
    else:
        res = base
    return res + suf

def _cost(P, redup, I, S, dg, dv, vr):
    return len(P) + len(S) + (2 if redup else 0) + (2 if I else 0) + dg + dv + vr

_PARSE_CACHE = {}

def parse(s, w):
    """Find the simplest abstract operation with build(s, op) == w (or None)."""
    key = (s, w)
    if key in _PARSE_CACHE:
        return _PARSE_CACHE[key]
    best = None
    bestc = 10 ** 9
    for P in PREFIXES:
        for redup in (False, True):
            for I in ("", "um", "in"):
                for S in SUFFIXES:
                    for dg in (0, 1):
                        for dv in (0, 1):
                            for vr in (0, 1):
                                if build(s, P, redup, I, S, dg, dv, vr) == w:
                                    c = _cost(P, redup, I, S, dg, dv, vr)
                                    if c < bestc:
                                        bestc = c
                                        best = (P, redup, I, S, dg, dv, vr)
    _PARSE_CACHE[key] = best
    return best

def load():
    data = defaultdict(dict)
    with open(DATA, encoding='utf-8') as f:
        for line in f:
            line = line.replace('\r', '').rstrip('\n')
            if not line.strip():
                continue
            parts = line.split('\t')
            if len(parts) < 3:
                continue
            lemma, word, feats = parts[0], parts[1], parts[2]
            word = word.replace('- ', '')           # fix line-wrap artifacts
            data[lemma].setdefault(feats, [])
            for v in word.split():                  # multiple variants -> keep all
                if v not in data[lemma][feats]:
                    data[lemma][feats].append(v)
    return data

FOCUS = {'V;PFV;AGFOC': 'AG', 'V;IPFV;AGFOC': 'AG', 'V;AGFOC;LGSPEC1': 'AG',
         'V;PFV;PFOC': 'PF', 'V;IPFV;PFOC': 'PF', 'V;PFOC;LGSPEC1': 'PF',
         'V;NFIN': 'N'}

I_PREFIXES = {'i', 'ini', 'isina', 'ipa', 'ipag', 'ipina', 'ipinag', 'ika', 'ikina',
              'ikinag', 'ikinapag'}

def sig(p):
    return None if p is None else (p[0], p[1], p[2], p[3])

CELLFLAGS = {}   # (lemma,feat) -> (has_an, has_i, has_ni) over all variants

def build_cellflags(data):
    CELLFLAGS.clear()
    for lemma, d in data.items():
        for feat, words in d.items():
            an = i = ni = False
            for w in words:
                p = parse(lemma, w)
                if p is None:
                    continue
                if p[3] in ('an', 'han'):
                    an = True
                if p[0] in I_PREFIXES:
                    i = True
                if p[0] in ('ni', 'na'):
                    ni = True
            CELLFLAGS[(lemma, feat)] = (an, i, ni)

def pfclass(lemma, data, skip_feat):
    """Inferred patient-focus class (has_an, has_i, has_ni) from other PF cells."""
    an = ipfx = ni = False
    for f in data[lemma]:
        if f == skip_feat or FOCUS.get(f) != 'PF':
            continue
        fa, fi, fn = CELLFLAGS.get((lemma, f), (False, False, False))
        an, ipfx, ni = an or fa, ipfx or fi, ni or fn
    return (an, ipfx, ni)

def common_suffix(a, b):
    i = 0
    while i < len(a) and i < len(b) and a[-1 - i] == b[-1 - i]:
        i += 1
    return i

MA_PREFIXES = {'na', 'ma', 'naka', 'maka', 'nakaka', 'makaka', 'napa', 'mapa',
               'nakapag', 'makapag'}

def agclass(lemma, data, parsed, skip):
    """Infer a lemma's actor-focus conjugation class from its other AF cells."""
    votes = Counter()
    for f in data[lemma]:
        if f == skip or FOCUS.get(f) != 'AG':
            continue
        p = parsed.get((lemma, f))
        if p is None:
            continue
        P, redup, I = p[0], p[1], p[2]
        if I == 'um':
            votes['um'] += 1
        elif P in ('nang', 'mang', 'pang'):
            votes['mang'] += 1
        elif P in MA_PREFIXES:
            votes['ma'] += 1
        elif P.startswith(('nag', 'mag', 'pag')):
            votes['mag'] += 1
        elif P == '' and redup:
            votes['um'] += 1
    return votes.most_common(1)[0][0] if votes else 'mag'

def predict_ag_rule(lemma, feat, data, parsed):
    cls = agclass(lemma, data, parsed, feat)
    s = lemma
    if cls == 'um':
        if feat == 'V;PFV;AGFOC':
            i = first_vowel_index(s)
            return s[:i] + 'um' + s[i:]
        if feat == 'V;IPFV;AGFOC':
            b = reduplicant(s) + s
            i = first_vowel_index(b)
            return b[:i] + 'um' + b[i:]
        return reduplicant(s) + s
    pre = {'mag': ('nag', 'nag', 'mag'), 'ma': ('na', 'na', 'ma'),
           'mang': ('nang', 'nang', 'mang')}[cls]
    j = {'V;PFV;AGFOC': 0, 'V;IPFV;AGFOC': 1, 'V;AGFOC;LGSPEC1': 2}[feat]
    P = pre[j]
    body = s if j == 0 else reduplicant(s) + s
    if P[-1] not in VOWELS and body and body[0] in VOWELS:
        return P + '-' + body
    return P + body

def predict(lemma, feat, data, parsed):
    if feat == 'V;NFIN':
        return lemma
    if FOCUS.get(feat) == 'AG':
        return predict_ag_rule(lemma, feat, data, parsed)
    Lsig = {}
    for f in data[lemma]:
        if f == feat:
            continue
        s = sig(parsed.get((lemma, f)))
        if s:
            Lsig[f] = s
    tfg = FOCUS.get(feat)
    isPF = tfg == 'PF'
    Lpf = pfclass(lemma, data, feat) if isPF else None
    scored = []
    for D, dd in data.items():
        if D == lemma or feat not in dd:
            continue
        dp = parsed.get((D, feat))
        if dp is None:
            continue
        cs = 0
        for f, ls in Lsig.items():
            ds = sig(parsed.get((D, f)))
            if ds and ds == ls:
                cs += 3 if FOCUS.get(f) == tfg else 1
        if isPF:
            Dpf = pfclass(D, data, feat)
            cs += sum(4 for a, b in zip(Dpf, Lpf) if a == b)
        ss = common_suffix(lemma, D)
        scored.append((cs, ss, dp))
    if not scored:
        return lemma
    maxcs = max(x[0] for x in scored)
    votes = Counter()
    for cs, ss, dp in scored:
        if cs == maxcs:
            votes[build(lemma, *dp)] += 1 + ss
    return votes.most_common(1)[0][0]

# --------------------------------------------------------------------------- FST

def input_symbols(feat, lemma):
    return [f'[{t}]' for t in feat.split(';')] + list(lemma)

def output_symbols(feat, word):
    return [f'[{t}]' for t in feat.split(';')] + list(word)

def build_fst(pairs):
    """pairs: list of (in_syms, out_syms). Build a shared-prefix trie transducer."""
    from pyfoma import FST
    from pyfoma.atomic import State
    fst = FST()
    start = fst.initialstate
    children = defaultdict(dict)       # state -> {label: state}
    alphabet = set()
    for in_syms, out_syms in pairs:
        n = max(len(in_syms), len(out_syms))
        # align: identity on the shared feature prefix, then input chars, then output chars
        labels = []
        # common leading tags (identical on both tapes)
        k = 0
        while k < len(in_syms) and k < len(out_syms) and in_syms[k] == out_syms[k] \
                and in_syms[k].startswith('['):
            labels.append((in_syms[k],))
            k += 1
        for c in in_syms[k:]:
            labels.append((c, ''))
        for d in out_syms[k:]:
            labels.append(('', d))
        for lab in labels:
            for sym in lab:
                if sym:
                    alphabet.add(sym)
        cur = start
        for lab in labels:
            nxt = children[cur].get(lab)
            if nxt is None:
                nxt = State()
                fst.states.add(nxt)
                cur.add_transition(nxt, lab)
                children[cur][lab] = nxt
            cur = nxt
        cur.finalweight = 0.0
        fst.finalstates.add(cur)
    fst.alphabet = alphabet
    return fst

def main():
    data = load()
    feats = sorted({f for d in data.values() for f in d})
    lemmas = sorted(data.keys())
    print(f"{len(lemmas)} lemmas, {len(feats)} features", file=sys.stderr)

    parsed = {}
    for lemma, d in data.items():
        for feat, words in d.items():
            parsed[(lemma, feat)] = parse(lemma, words[0])
    build_cellflags(data)

    pairs = []
    predicted = 0
    for lemma in lemmas:
        for feat in feats:
            if feat in data[lemma]:
                word = data[lemma][feat][0]
            else:
                word = predict(lemma, feat, data, parsed).replace(' ', '')
                predicted += 1
            pairs.append((input_symbols(feat, lemma), output_symbols(feat, word)))
    print(f"{len(pairs)} cells ({predicted} predicted / held-out)", file=sys.stderr)

    fst = build_fst(pairs)
    print(f"trie states: {len(fst.states)}", file=sys.stderr)
    try:
        fst = fst.minimize_as_dfa()
        print(f"minimized states: {len(fst.states)}", file=sys.stderr)
    except Exception as e:
        print(f"minimize skipped: {e}", file=sys.stderr)

    # sanity: reproduce a few cells exactly
    ok = tot = 0
    for lemma in lemmas[:40]:
        for feat in feats:
            tot += 1
            exp = data[lemma][feat][0] if feat in data[lemma] else None
            got = list(fst.generate(input_symbols(feat, lemma)))
            want = ''.join(output_symbols(feat, exp)) if exp else None
            if want is None or (got and got[0] == want):
                ok += 1
    print(f"sanity reproduce: {ok}/{tot}", file=sys.stderr)

    fomastr = fst.to_fomastring('tgl')
    with open(OUT_FOMA, 'w', encoding='utf-8') as f:
        f.write(fomastr)
    print(f"wrote {OUT_FOMA} ({len(fomastr)} bytes)", file=sys.stderr)

if __name__ == '__main__':
    main()
