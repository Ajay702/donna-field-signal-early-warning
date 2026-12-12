"""Speech-to-text style noise, used only by the generator.

Field reps dictate notes by voice, so brand names arrive misheard: letters that sound alike swap (c/k, v/w, ph/f),
compound names split in two, double letters collapse, accents vanish. These rules are deliberately different from
the canonicalizer's phonetic folding, so the canonicalizer is not just undoing a function it knows.
"""
import random

SWAPS = [
    ("c", "k"), ("k", "c"), ("ph", "f"), ("v", "w"), ("w", "v"), ("ei", "ai"), ("ie", "i"), ("oe", "u"),
    ("ou", "u"), ("z", "s"), ("s", "z"), ("y", "i"), ("qu", "kw"), ("x", "ks"), ("ll", "l"), ("tt", "t"),
    ("ch", "sh"), ("ee", "e"), ("o", "oh"), ("a", "ah"), ("er", "a"), ("au", "o"), ("ij", "ei"), ("ui", "oei"),
]


def _swap(word, rng):
    low = word.lower()
    options = [(a, b) for a, b in SWAPS if a in low]
    if not options:
        return word
    a, b = rng.choice(options)
    i = low.find(a)
    starts = [j for j in range(len(low)) if low.startswith(a, j)]
    i = rng.choice(starts)
    out = word[:i] + b + word[i + len(a):]
    return out


def _split(word, rng):
    if len(word) < 7 or " " in word:
        return word
    i = rng.randint(3, len(word) - 3)
    return word[:i] + " " + word[i:].lower()


def _double(word, rng):
    i = rng.randrange(1, len(word))
    if not word[i].isalpha():
        return word
    return word[:i] + word[i] + word[i:]


def _drop(word, rng):
    if len(word) < 6:
        return word
    i = rng.randrange(1, len(word) - 1)
    return word[:i] + word[i + 1:]


def garble(name, rng, level=0.55):
    """Return a misheard version of a brand name. ``level`` is the chance of at least one edit."""
    out = name
    if rng.random() < 0.5:
        out = out.lower()
    if rng.random() >= level:
        return out
    edits = 1 if rng.random() < 0.7 else 2
    for _ in range(edits):
        r = rng.random()
        if r < 0.55:
            out = _swap(out, rng)
        elif r < 0.75:
            out = _split(out, rng)
        elif r < 0.9:
            out = _double(out, rng)
        else:
            out = _drop(out, rng)
    return out


def strip_accents_sometimes(text, rng, p=0.3):
    if rng.random() >= p:
        return text
    table = str.maketrans("éèêëàâäôöûüùîïç", "eeeeaaaoouuuiic")
    return text.translate(table)


if __name__ == "__main__":
    r = random.Random(1)
    for n in ["Korvanta", "Winterkrans", "Mehlhaus Group", "Proteo Bake", "Butterwijk"]:
        print(n, [garble(n, r) for _ in range(6)])
