"""Build the two drug dictionaries from the Indian Medicine Dataset.

    pip install wordfreq
    python build_lexicon.py

Downloads the raw list to data/ (not in Git) and writes:
    lexicon/drug_lexicon.csv   full names, for finding and replacing misheard drugs
    lexicon/count_words.csv    one key word per drug, for choosing the best transcript
Nothing here uses Eka, so both stay independent of the test data.
Source: https://github.com/junioralive/Indian-Medicine-Dataset (MIT licence)
"""
import re
import unicodedata
import urllib.request
from pathlib import Path

import pandas as pd
from wordfreq import zipf_frequency

URL = ("https://raw.githubusercontent.com/junioralive/Indian-Medicine-Dataset/"
       "main/DATA/indian_medicine_data.csv")
RAW = Path("data/indian_medicine_data.csv")
OUT = Path("lexicon/drug_lexicon.csv")
COUNT_OUT = Path("lexicon/count_words.csv")

COMMON = 3.0      # Zipf score: 3 = about once per million words of English
COMMON_GENERIC = 4.0  # one-word generics may be more common ("calcium"), but not as common as "iron"
KEEP = {"insulin"}     # a common word that only appears inside longer ingredient names
MIN_LETTERS = 4   # the authors' code never corrects phrases shorter than this
MAX_WORDS = 5     # longer ingredient entries are descriptions, not names

# A brand name ends at the first of these words, or at the first number.
FORMS = set("""
tablet tablets capsule capsules injection syrup suspension oral cream dry drop drops eye ear
nasal gel ointment solution lotion infusion soap spray powder expectorant shampoo inhaler
softgel softgels liquid wash vaginal vaccine kit combipack respules rotacap rotacaps transcaps
sachet granules paste patch suppository enema foam emulsion pessary lozenge gargle mouthwash
mouth dusting soft gelatin sugar free strip vial ampoule prefilled syringe pen cartridge
elixir linctus paint oil balm scrub serum facewash face bar roll sterile topical
for with of in and
""".split())
UNITS = set("mg mcg gm g ml iu miu lakh million".split())
# Variant labels after a brand ("Zerodol SP", "Augmentin 625 Duo"). Labels of up to 3 letters
# count as variants too. Both the brand and the variant are kept; the "base" column links them.
VARIANTS = set("""plus forte kid kids duo trio max gold junior paed paediatric pediatric
                  neo new ultra super active total advance advanced extra""".split())


def words_of(text):
    text = unicodedata.normalize("NFD", str(text).lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn").replace("'", "")
    return re.findall(r"[a-z0-9.]+", text)


def is_common(word):
    return zipf_frequency(word, "en") >= COMMON


def is_label(word):
    return len(word) <= 3 or word in VARIANTS


def split_product(product):
    """'Augmentin 625 Duo Tablet' -> ('augmentin', 'augmentin duo')"""
    kept, labels, after_number = [], [], False
    for w in (w.strip(".") for w in words_of(product)):
        if not w:
            continue
        if w[0].isdigit() or (after_number and w in UNITS):
            after_number = True          # skip strengths, but look for a label after them
        elif w in FORMS or w in UNITS and kept:
            break
        elif not after_number:
            kept.append(w)
        elif is_label(w):
            labels.append(w)
        else:
            break
    while len(kept) > 1 and is_label(kept[-1]):
        labels.insert(0, kept.pop())
    base = " ".join(kept)
    return base, " ".join([base] + labels)


def generic_of(composition):
    return " ".join(w.strip(".") for w in words_of(re.sub(r"\(.*", "", str(composition)))).strip()


def usable(term, is_generic):
    parts = term.split()
    if len(term.replace(" ", "")) < MIN_LETTERS or len(parts) > MAX_WORDS:
        return False
    if is_generic:
        return True
    # A one-word brand must be an uncommon word ("smile" is dropped, "pan d" is kept).
    return len(parts) > 1 or any(len(p) >= MIN_LETTERS and not is_common(p) for p in parts)


def key_word(term, limit):
    """The one word that identifies a drug: 'cefpodoxime proxetil' -> 'cefpodoxime'"""
    for w in term.split():
        if len(w) >= MIN_LETTERS and w.isalpha() and zipf_frequency(w, "en") < limit:
            return w
    return ""


def main():
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading the raw list (32 MB)...")
        urllib.request.urlretrieve(URL, RAW)
    raw = pd.read_csv(RAW, dtype=str, keep_default_na=False)

    names = pd.DataFrame(raw["name"].map(split_product).tolist(), columns=["base", "full"])
    brands = names["base"].value_counts()
    variants = names[names["full"] != names["base"]].groupby(["base", "full"]).size()
    comps = pd.concat([raw["short_composition1"], raw["short_composition2"]])
    generics = comps[comps.str.strip() != ""].map(generic_of).value_counts()

    # "cefpodoxime proxetil" is usually just called "cefpodoxime".
    short = {g.split()[0] for g in generics.index if " " in g}
    short = {s for s in short if len(s) >= 5 and s.isalpha() and not is_common(s)} | KEEP

    rows = {}
    for term, n in generics.items():
        if usable(term, True):
            rows[term] = ["generic", n]
    for term in short:
        rows.setdefault(term, ["generic", 0])
    generic_words = {w for t in rows for w in t.split() if len(w) >= 5 and not is_common(w)}
    for term, n in brands.items():
        # "davaindia ramipril" is a shop label plus a generic we already have.
        if " " in term and term not in rows and generic_words & set(term.split()):
            continue
        if usable(term, False):
            if term in rows:
                rows[term] = ["both", rows[term][1] + n]
            else:
                rows[term] = ["brand", n]

    records = [(t, k, n, "") for t, (k, n) in rows.items()]
    for (base, full), n in variants.items():
        if full in rows or len(full.split()) > MAX_WORDS or rows.get(base, [""])[0] == "generic":
            continue
        # "pan d" is kept even though "pan" alone is too common to be in the list.
        if (base in rows or usable(full, False)) and not (" " in base and generic_words & set(base.split())):
            records.append((full, "variant", n, base))
    lex = pd.DataFrame(records, columns=["term", "kind", "products", "base"])
    lex = lex.sort_values("term").reset_index(drop=True)
    OUT.parent.mkdir(exist_ok=True)
    lex.to_csv(OUT, index=False, lineterminator="\n")
    print(f"{len(lex):,} terms written to {OUT}")
    print(lex["kind"].value_counts().to_string())

    # Variants are left out: "zerodol sp" is already counted through "zerodol".
    # Short names go first; a longer name adds a word only if none of its words is counted yet,
    # so "calcium citrate" counts once, through "calcium".
    words = {}
    names_only = lex[lex["kind"] != "variant"]
    for term, kind in sorted(zip(names_only["term"], names_only["kind"]), key=lambda t: len(t[0].split())):
        if " " not in term or not any(w in words for w in term.split()):
            one_word_generic = kind != "brand" and " " not in term
            word = key_word(term, COMMON_GENERIC if one_word_generic else COMMON)
            if word:
                words.setdefault(word, set()).add("brand" if kind == "brand" else "generic")
    count = pd.DataFrame(sorted((w, "both" if len(k) == 2 else next(iter(k))) for w, k in words.items()),
                         columns=["word", "kind"])
    count.to_csv(COUNT_OUT, index=False, lineterminator="\n")
    print(f"{len(count):,} words written to {COUNT_OUT}")


if __name__ == "__main__":
    main()
