"""Turn a noisy multilingual visit note into canonical signal events.

Steps:
1. Fold the text (lower case, accents removed, punctuation to spaces) keeping character positions, so every match
   can be shown back to a manager as an excerpt of the original note.
2. Objection categories: phrase tables per language, matched at word boundaries in any language (reps code-switch).
3. Product and competitor names: every span of 1-3 tokens is joined without spaces (speech-to-text splits
   compounds: "Butter wijk") and compared with the alias table:
     exact alias                    -> score 1.0
     fuzzy                          -> max(edit similarity, edit similarity of phonetic keys - 0.02)
   Candidates come from a character-trigram index. A match is kept only if its score is at least ``tau`` and
   beats the runner-up signal by ``margin``; otherwise the engine abstains. Ordinary bakery words ("brioche",
   "ciabatta") are never matched on their own.
4. Overlapping matches are resolved greedily, best score first, longer span first.
"""
import re
import unicodedata

from . import catalog

STOP = set(catalog.COMMON_WORDS) | {
    "their", "there", "these", "which", "about", "would", "today", "visit", "voor", "naar", "hebben", "wordt",
    "werden", "heute", "durch", "eine", "einen", "nicht", "avec", "pour", "dans", "leur", "leurs", "chez",
    "samples", "offer", "range", "pallets", "testen", "proeven", "stalen", "muster", "angebot",
    "boulanger", "boulangers", "bakers", "bakkers", "backer", "bakker", "baker", "brochure", "printemps",
}

_FOLD = {"ß": "s", "æ": "a", "œ": "o", "ø": "o"}


def fold(text):
    """Lower case, strip accents, punctuation -> space. Output has the same length as the input."""
    out = []
    for ch in text:
        c = _FOLD.get(ch.lower())
        if c is None:
            d = unicodedata.normalize("NFKD", ch.lower())
            c = next((x for x in d if not unicodedata.combining(x)), " ")
        out.append(c if c.isalnum() else " ")
    return "".join(out)


_PHON = [("sch", "s"), ("ph", "f"), ("ck", "k"), ("qu", "k"), ("x", "ks"), ("c", "k"), ("ij", "i"),
         ("y", "i"), ("w", "f"), ("v", "f"), ("z", "s"), ("ei", "ai"), ("ie", "i"), ("oe", "u"), ("ou", "u"),
         ("ee", "e"), ("h", "")]


def phonetic(s):
    """A coarse multilingual sound key: letters that dictation confuses map to one symbol."""
    for a, b in _PHON:
        s = s.replace(a, b)
    out = []
    for ch in s:
        if not out or out[-1] != ch:
            out.append(ch)
    return "".join(out)


def similarity(a, b):
    """1 - Levenshtein distance / longer length."""
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if not la or not lb:
        return 0.0
    if abs(la - lb) > max(la, lb) * 0.4:
        return 0.0
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != b[j - 1]))
        prev = cur
    return 1.0 - prev[lb] / max(la, lb)


def _grams(s):
    s = f"#{s}#"
    return {s[i:i + 3] for i in range(len(s) - 2)}


class Canonicalizer:
    def __init__(self, tau=0.8, margin=0.04):
        self.tau, self.margin = tau, margin
        self.alias = {}  # compact alias -> signal id
        for sid, names in catalog.name_aliases().items():
            for name, _lang in names:
                self.alias[fold(name).replace(" ", "")] = sid
        self.forms = [(a, phonetic(a), sid) for a, sid in self.alias.items()]
        self.index = {}
        for k, (a, p, _sid) in enumerate(self.forms):
            for g in _grams(a) | _grams(p):
                self.index.setdefault(g, set()).add(k)
        phrases = []
        for key, spec in catalog.OBJECTIONS.items():
            for lang in catalog.LANGS:
                for ph in spec.get(lang, []):
                    phrases.append((fold(ph).strip(), "objection:" + key))
        phrases.sort(key=lambda x: -len(x[0]))
        self.phrase_sig = {p: s for p, s in phrases}
        self.phrase_re = re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(p).replace(r"\ ", " +") for p, _ in phrases) + r")(?![a-z0-9])")
        self._memo = {}

    # ------------------------------------------------------------ names
    def score_span(self, compact):
        """Best and runner-up (signal, score) for a joined span, memoised."""
        hit = self._memo.get(compact)
        if hit is not None:
            return hit
        sid = self.alias.get(compact)
        if sid:
            res = ((sid, 1.0), (None, 0.0))
        else:
            p = phonetic(compact)
            counts = {}
            for g in _grams(compact) | _grams(p):
                for k in self.index.get(g, ()):
                    counts[k] = counts.get(k, 0) + 1
            best = {}
            for k, c in counts.items():
                if c < 3:
                    continue
                a, ap, s = self.forms[k]
                sc = max(similarity(compact, a), similarity(p, ap) - 0.02)
                if sc > best.get(s, 0):
                    best[s] = sc
            ranked = sorted(best.items(), key=lambda x: -x[1])[:2] + [(None, 0.0), (None, 0.0)]
            res = (ranked[0], ranked[1])
        self._memo[compact] = res
        return res

    def extract(self, text, tau=None):
        """Return matches: dicts with signal, start, end (character offsets in ``text``), score, surface."""
        tau = self.tau if tau is None else tau
        f = fold(text)
        found = []
        for m in self.phrase_re.finditer(f):
            key = re.sub(" +", " ", m.group(1))
            found.append((1.0, m.end() - m.start(), m.start(), m.end(), self.phrase_sig[key]))
        toks = [(m.start(), m.end(), m.group()) for m in re.finditer(r"[a-z0-9]+", f)]
        for i in range(len(toks)):
            for n in (1, 2, 3):
                if i + n > len(toks):
                    break
                span = toks[i:i + n]
                words = [w for _, _, w in span]
                compact = "".join(words)
                if len(compact) < 5 or len(compact) > 24:
                    continue
                if compact not in self.alias and n == 1 and words[0] in STOP:
                    continue
                (sid, sc), (sid2, sc2) = self.score_span(compact)
                if sid and sc >= tau and sc - sc2 >= self.margin * (sc < 1.0):
                    found.append((sc, len(compact), span[0][0], span[-1][1], sid))
        found.sort(key=lambda x: (-x[0], -x[1]))
        taken, out = [], []
        for sc, _ln, a, b, sid in found:
            if any(a < y and x < b for x, y in taken):
                continue
            taken.append((a, b))
            out.append({"signal": sid, "start": a, "end": b, "score": round(sc, 3), "surface": text[a:b]})
        out.sort(key=lambda m: m["start"])
        return out

    def signals(self, text, tau=None):
        return frozenset(m["signal"] for m in self.extract(text, tau))


def prf(pred_sets, gold_sets):
    tp = fp = fn = 0
    for p, g in zip(pred_sets, gold_sets):
        tp += len(p & g)
        fp += len(p - g)
        fn += len(g - p)
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
