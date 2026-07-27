#!/usr/bin/env python3
"""Build an FST for Zapotec (zpv) verb reinflection.

Input/output contract
----------------------
The FST reads an input built as the morphological feature tags first (each
feature wrapped in square brackets, e.g. ``[V][POT]``) followed by each
character of the *lemma* (column 1 of the data, boundary ``+`` markers
included).  Every symbol is an atomic single-quoted PyFoma symbol, e.g.

    '[V]''[POT]''u''+''z''u'

The output repeats the feature tags and then emits each character of the
inflected wordform, again as atomic quoted symbols.

Strategy
--------
We must generalise to unseen lemma+feature combinations (and, as the dev set
shows, to a few completely unseen lemmas as well), so the FST is built as a
*pure rule system* rather than a lookup table.  The rules were inferred from the
training data:

  * The underlying lemma encodes its aspect class through a leading ``u+``/``a+``
    aspect-neutral prefix.  These classes are almost perfectly regular:
        HAB : r  + lemma            ('+' deleted)
        PFV : ba + stem-after-prefix
        POT : gú/gá + stem-after-prefix
  * The bare ("none") class is largely lexically idiosyncratic for PFV/POT.  We
    use the most reliable sub-regularities:
        HAB : r + lemma
        PFV : i- -> b+ ,  bw- -> gul+ ,  onset-conditioned bi-/guy-, else gu+
        POT : a- -> gâ+ ,  i- -> dxî+ ,  else gí+

Everything is expressed as input-disjoint branches, so the union determinises to
a functional, minimal transducer.
"""

from pyfoma import FST

TRAIN = "/workspace/data/zpv.trn"


# --------------------------------------------------------------------------- #
# Alphabet
# --------------------------------------------------------------------------- #
def load_chars(path):
    chars = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            lemma, form, _ = line.split("\t")
            chars |= set(lemma)
            chars |= set(form)
    return sorted(chars)


ALLCHARS = load_chars(TRAIN)


# --------------------------------------------------------------------------- #
# Regex helpers (each symbol is single-quoted so it is an atomic symbol)
# --------------------------------------------------------------------------- #
def q(sym):
    return "'" + sym + "'"


def id_of(chars):
    """Identity acceptor over a set of characters (acts as identity relation)."""
    return "(" + " | ".join(q(c) for c in chars) + ")"


def neg(exclude):
    """Identity over every character except those in `exclude`."""
    return id_of([c for c in ALLCHARS if c not in exclude])


ANY = id_of(ALLCHARS)                       # copy any single char
NONPLUS = id_of([c for c in ALLCHARS if c != "+"])   # copy any char but '+'
NONPLUS_NOG = id_of([c for c in ALLCHARS if c not in ("+", "g")])
COPYX = "( " + NONPLUS + " | ('+':'') )"    # copy any char, delete '+'
STAR = "( " + COPYX + " )*"                 # copy remaining chars, deleting '+'

# Stem after the aspect-neutral u+/a+ prefix, used for the PFV/POT branches.
# Like STAR, but a `g+` morpheme sitting immediately after the prefix is deleted
# (u+g+aku -> ...aku), matching the completive/potential forms.  The five
# alternatives partition the stem by its first symbol so the result stays
# functional.  (In the habitual this g is kept, so HAB just uses STAR.)
REST_G = ("( (('g' '+'):'') " + STAR
          + " | " + q("g") + " " + NONPLUS + " " + STAR
          + " | " + q("g")
          + " | " + NONPLUS_NOG + " " + STAR
          + " | '' )")

TAGS = {
    "HAB": "'[V]' '[HAB]'",
    "PFV": "'[V]' '[PFV]'",
    "POT": "'[V]' '[POT]'",
}


def ins(s):
    """Insert the literal string `s` on the output side (epsilon on input)."""
    return " ".join("('':%s)" % q(c) for c in s)


# --------------------------------------------------------------------------- #
# Branch construction
# --------------------------------------------------------------------------- #
clauses = []


def clause(*parts):
    clauses.append("( " + " ".join(parts) + " )")


# ----- HABITUAL: r- + lemma, for every class -----
clause(TAGS["HAB"], ins("r"), STAR)

# ----- PERFECTIVE -----
# regular u+/a+ classes -> ba + stem  (g+ after the prefix deletes)
clause(TAGS["PFV"], "(('u' '+'):('b' 'a'))", REST_G)
clause(TAGS["PFV"], "(('a' '+'):('b' 'a'))", REST_G)
# none class
clause(TAGS["PFV"], ins("b"), id_of(["i", "î", "ĭ", "í"]), STAR)  # i(-family)- -> b+
clause(TAGS["PFV"], "(('b' 'w'):('g' 'u' 'l'))", STAR)            # bw- -> gul+
clause(TAGS["PFV"], ins("gu"), q("b"), neg({"w"}), STAR)          # b(!w)- -> gu+
clause(TAGS["PFV"], ins("bi"), q("d"), q("z"), q("h"), STAR)      # dzh- -> bi+
clause(TAGS["PFV"], ins("gu"), q("d"), q("z"), neg({"h"}), STAR)  # dz(!h)- -> gu+
clause(TAGS["PFV"], ins("gu"), q("d"), q("x"), STAR)              # dx- -> gu+
clause(TAGS["PFV"], ins("bi"), q("d"), neg({"z", "x"}), STAR)     # d(!z,x)- -> bi+
clause(TAGS["PFV"], ins("bi"), q("t"), STAR)                      # t- -> bi+
clause(TAGS["PFV"], ins("bi"), q("z"), q("h"), STAR)             # zh- -> bi+
clause(TAGS["PFV"], ins("gu"), q("z"), neg({"h"}), STAR)         # z(!h)- -> gu+
clause(TAGS["PFV"], ins("bi"), q("g"), STAR)                     # g- -> bi+
clause(TAGS["PFV"], ins("bi"), q("r"), STAR)                     # r- -> bi+
clause(TAGS["PFV"], ins("guy"), q("u"), neg({"+"}), STAR)        # u(none)- -> guy+
clause(TAGS["PFV"], ins("gu"), q("a"), neg({"+"}), STAR)         # a(none)- -> gu+
# default onset -> gu+
PFV_SPECIAL_FIRST = {"i", "î", "ĭ", "í", "b", "d", "t", "z", "g", "r", "u", "a", "+"}
clause(TAGS["PFV"], ins("gu"),
       id_of([c for c in ALLCHARS if c not in PFV_SPECIAL_FIRST]), STAR)

# ----- POTENTIAL -----
# regular u+/a+ classes  (g+ after the prefix deletes)
clause(TAGS["POT"], "(('u' '+'):('g' 'ú'))", REST_G)            # u+ -> gú
clause(TAGS["POT"], "(('a' '+'):('g' 'á'))", REST_G)            # a+ -> gá
# none class
clause(TAGS["POT"], "(('a':('g' 'â')))", neg({"+"}), STAR)      # a(none)- -> gâ+
clause(TAGS["POT"], "(('e':('g' 'ê')))", neg({"+"}), STAR)      # e(none)- -> gê+
clause(TAGS["POT"], "(('i':('d' 'x' 'î')))", STAR)             # i- -> dxî+
clause(TAGS["POT"], ins("dx"), id_of(["î", "ĭ", "í"]), STAR)   # î/ĭ/í- -> dx+ (keep vowel)
clause(TAGS["POT"], "(('u':('g' 'û')))", neg({"+"}), STAR)      # u(none)- -> gû+
# default onset -> gí+
POT_SPECIAL_FIRST = {"a", "e", "i", "î", "ĭ", "í", "u", "+"}
clause(TAGS["POT"], ins("gí"),
       id_of([c for c in ALLCHARS if c not in POT_SPECIAL_FIRST]), STAR)


# --------------------------------------------------------------------------- #
# Assemble, determinise, minimise
# --------------------------------------------------------------------------- #
regex = " | ".join(clauses)
fst = FST.re(regex)
fst = fst.determinize()
fst = fst.minimize()

print("states after minimisation:", len(fst.states))
print("is_functional:", fst.is_functional())

fomastring = fst.to_fomastring()
with open("test.foma", "w", encoding="utf-8") as fh:
    fh.write(fomastring)
print("wrote test.foma")
