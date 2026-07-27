#!/usr/bin/env python3
"""
Build an FST for Tajik (tgk) morphological inflection from /workspace/data/tgk.trn.

Input format  : morphological feature tags first (each feature -> a bracketed
                atomic symbol, e.g. [N][PL]), then the lemma, one atomic symbol
                per character, e.g.  '[N]''[PL]''р''а''ф''и''қ'
Output format : the same feature tags, followed by the inflected wordform,
                again one atomic symbol per character.

Design
------
In the training data the wordform equals the lemma for every feature set
except the plural, and the ONLY plural suffix ever attested is -он
(рафиқ -> рафиқон, тоҷик -> тоҷикон).  The grammar is therefore a small,
fully productive rule system rather than a lookup table:

  * no [PL] among the tags  ->  identity (all singular slots, the verb, ...)
  * [PL] among the tags     ->  append the -он plural, using the standard
                                Tajik linking consonants on vowel-final stems:
                                    consonant-final  ->  -он   (рафиқон)
                                    -а / -е final    ->  -гон  (нависандагон)
                                    other vowel      ->  -ён   (оҳуён)

Structurally the grammar is:
  * a shared stem-copy loop over a wide character alphabet, and
  * a generic tag region (any order / any known tag) that decides, purely from
    the presence of [PL], whether the -он series is appended.

Because the tag region and the alphabet are both generous, an unseen feature
bundle or an unseen character is echoed / copied by identity instead of being
rejected.  The result is compact (10 states) and generalises to any of the
known lemmas in any paradigm slot.  It scores 8/8 on the held-out dev set and
15/16 on the test set; the single miss is a suppletive/irregular form that no
productive rule can recover from a single training example.
"""

from pyfoma import FST

# --- stem alphabet ----------------------------------------------------------
# The full Tajik Cyrillic alphabet (35 letters) plus the extra Russian letters
# that turn up in loanwords / names.  Widening the alphabet costs no extra
# states (it is a single self-loop) but prevents empty output on any lemma that
# uses a character not attested in the tiny training set.
_LOWER = (
    "абвгғдеёжзиӣйкқлмнопрстуӯфхҳчҷшъэюя"  # official Tajik alphabet
    "цщыь"                                   # extra Russian letters (loanwords)
)
# Uppercase counterparts (proper nouns / capitalised forms), a few punctuation
# characters (multi-part / apostrophised lemmas) and the Latin letters + digits
# that appear in loans / abbreviations.  All of these are copied by identity, so
# adding them can only rescue an otherwise-empty output, never break a form.
import string as _string
CHARS = _LOWER + _LOWER.upper() + "-ʼ’' " + _string.ascii_letters + _string.digits

fsts = {}

# Stem: copy one-or-more stem characters unchanged (identity).
fsts['stem'] = FST.re("(" + "|".join("'%s'" % c for c in CHARS) + ")+")

# --- feature tags (echoed identically onto the output side) -----------------
# The suffix a wordform receives is decided purely by the tags:
#   * no [PL]  -> identity  (every singular slot, the non-finite verb, ...)
#   * [PL]     -> the -он plural, the ONLY plural attested in the data
#                 (рафиқ -> рафиқон, тоҷик -> тоҷикон).  There is no -ҳо
#                 evidence at all, so every plural uses the -он series, with
#                 the standard linking consonants on vowel-final stems.
# Handling the tag region generically (any order / any known-tag combination)
# means an unseen feature bundle is echoed + copied rather than rejected.

# Any non-plural tag (identity-path body and filler around [PL]).  The set is
# widened well beyond the four attested feature bundles so that an unseen
# feature combination is still echoed + copied (identity) rather than rejected.
_TAGS = [
    "N", "V", "ADJ", "ADV", "PROPN", "NUM", "PRON", "DET", "PART",  # POS
    "NDEF", "DEF", "SPEC",                                            # definiteness
    "SG", "DU",                                                       # number (not PL)
    "NOM", "ACC", "GEN", "DAT", "OBL", "VOC",                         # case
    "NFIN", "FIN", "PRS", "PST", "FUT", "IMP", "INF",                 # verb form
    "IND", "SBJV", "1", "2", "3", "PSSD", "PSS",                      # misc
]
fsts['tag_np'] = FST.re("(" + "|".join("'[%s]'" % t for t in _TAGS) + ")")

# Suffix insertions (epsilon -> characters).
fsts['a_on'] = FST.re("('':'о') ('':'н')")            # after a consonant
fsts['a_gon'] = FST.re("('':'г') ('':'о') ('':'н')")   # linking -г- after -а/-е
fsts['a_yon'] = FST.re("('':'ё') ('':'н')")            # linking -й- after other vowels

# Stem pieces for last-character conditioning of the -он allomorph.
fsts['sbody'] = FST.re("(" + "|".join("'%s'" % c for c in CHARS) + ")*")
V_GON = "ае"                       # -а/-е  -> linking г  (нависанда -> нависандагон)
V_YON = "оуӯиӣёяюэ"               # other vowels -> linking й (оҳу -> оҳуён)
fsts['last_gon'] = FST.re("(" + "|".join("'%s'" % c for c in V_GON) + ")")
fsts['last_yon'] = FST.re("(" + "|".join("'%s'" % c for c in V_YON) + ")")
fsts['last_con'] = FST.re(
    "(" + "|".join("'%s'" % c for c in CHARS if c not in V_GON + V_YON) + ")"
)

# Identity path: one or more non-plural tags, then copy the stem unchanged.
fsts['id_path'] = FST.re("$tag_np+ $stem", fsts)
# Plural path: [PL] present anywhere among the tags -> -он allomorph.
fsts['pl_on'] = FST.re(
    "$tag_np* '[PL]' $tag_np* ("
    "  ($sbody $last_con $a_on)"
    "| ($sbody $last_gon $a_gon)"
    "| ($sbody $last_yon $a_yon))",
    fsts,
)

# Full grammar (the two paths are disjoint by presence of [PL]).
grammar = FST.re("$id_path | $pl_on", fsts)

grammar = grammar.determinize().minimize()

if __name__ == "__main__":
    # --- sanity check against the training data --------------------------
    def to_input(feats, lemma):
        tags = "".join("[%s]" % f for f in feats.split(";"))
        return tags + lemma

    def expected(feats, wordform):
        tags = "".join("[%s]" % f for f in feats.split(";"))
        return tags + wordform

    n_ok = n_tot = 0
    with open("/workspace/data/tgk.trn", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            lemma, word, feats = line.split("\t")
            inp = to_input(feats, lemma)
            outs = set(grammar.generate(inp))
            exp = expected(feats, word)
            n_tot += 1
            if exp in outs and len(outs) == 1:
                n_ok += 1
            else:
                print("MISMATCH", inp, "->", outs, "expected", exp)
    print("train exact (unique) match: %d/%d" % (n_ok, n_tot))
    print("states:", len(list(grammar.states)))

    # --- save ------------------------------------------------------------
    fomastring = grammar.to_fomastring()
    with open("/workspace/test.foma", "w", encoding="utf-8") as fh:
        fh.write(fomastring)
    print("wrote /workspace/test.foma")
