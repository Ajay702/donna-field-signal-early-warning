"""The synthetic org's catalog: regions, products, competitors and objection categories.

Everything here is fictional. The org sells bakery and pastry ingredients to bakeries, a setting chosen because
field-sales teams in that market write exactly the kind of visit notes this engine reads.

Each signal has a canonical id (``product:korvanta``) and per-language aliases. The canonicalizer only sees the
alias tables; the generator additionally knows how to garble names the way speech-to-text does.
"""

REGIONS = {
    "nl": {"name": "Randstad", "lang": "nl"},
    "fr": {"name": "Wallonia", "lang": "fr"},
    "de": {"name": "Bavaria", "lang": "de"},
    "en": {"name": "UK and Ireland", "lang": "en"},
}
REGION_IDS = list(REGIONS)
LANGS = ["en", "nl", "de", "fr"]

# 30 fictional product brands, ordered by popularity (rank 1 = most mentioned).
# value: (display name, {lang: [local aliases]})
PRODUCTS = [
    ("Korvanta", {}),
    ("Brioletto", {}),
    ("Fermadoro", {}),
    ("Crustelle", {}),
    ("Mielvita", {}),
    ("Glanzor", {"de": ["Glanzor Glasur"]}),
    ("Dolcivo", {}),
    ("Vollkernix", {}),
    ("Pannatop", {}),
    ("Zuurdeco", {"fr": ["Levain Deco"], "de": ["Sauerdeco"]}),
    ("Cremelia", {}),
    ("Frutabel", {}),
    ("Levisto", {}),
    ("Kornello", {}),
    ("Glacea", {}),
    ("Rustica Plus", {}),
    ("Spelzano", {}),
    ("Butterwijk", {"de": ["Butterreich"], "fr": ["Beurrevik"]}),
    ("Nocciolux", {}),
    ("Vanidor", {}),
    ("Hafermond", {"nl": ["Havermaan"], "fr": ["Avoine Lune"]}),
    ("Ciabrio", {}),
    ("Croquella", {}),
    ("Sesamir", {}),
    ("Fibravit", {}),
    ("Proteo Bake", {}),
    ("Vita Grain", {}),
    ("Tartelino", {}),
    ("Winterkrans", {"de": ["Winterkranz"], "fr": ["Couronne d'hiver"], "en": ["Winter Wreath"]}),
    ("Zomerfris", {"de": ["Sommerfrisch"], "fr": ["Fraicheur d'ete"], "en": ["Summer Fresh"]}),
]

COMPETITORS = [
    ("Mehlhaus Group", {"*": ["Mehlhaus"]}),
    ("Boulangex", {}),
    ("Graanwerk", {}),
    ("Farinova", {}),
    ("Bakeright", {}),
    ("Levurex", {}),
    ("Patisco", {}),
    ("Doughmark", {}),
]

# Objection categories: canonical id -> phrases the canonicalizer looks for, per language. Phrases are matched on
# normalised text (lower case, no accents, single spaces) at word boundaries.
OBJECTIONS = {
    "price": {
        "label": "Price too high",
        "en": ["too expensive", "price is too high", "prices are too high", "price increase", "too pricey"],
        "nl": ["te duur", "prijs te hoog", "prijsverhoging", "prijzen te hoog", "prijs is te hoog"],
        "de": ["zu teuer", "preis zu hoch", "preiserhohung", "preise zu hoch", "preis ist zu hoch"],
        "fr": ["trop cher", "prix trop eleve", "hausse de prix", "hausse des prix", "prix est trop eleve"],
    },
    "lead_time": {
        "label": "Delivery too slow",
        "en": ["delivery takes too long", "late delivery", "late deliveries", "lead time"],
        "nl": ["levering te laat", "levertijd", "te late levering", "levering duurt te lang"],
        "de": ["lieferzeit", "lieferung zu spat", "lieferung dauert zu lange"],
        "fr": ["delai de livraison", "livraison en retard", "livraison trop lente"],
    },
    "quality": {
        "label": "Quality complaint",
        "en": ["quality issue", "quality problem", "complaint about quality", "inconsistent quality"],
        "nl": ["kwaliteitsprobleem", "klacht over kwaliteit", "wisselende kwaliteit"],
        "de": ["qualitatsproblem", "reklamation", "schwankende qualitat"],
        "fr": ["probleme de qualite", "plainte qualite", "qualite irreguliere"],
    },
    "contract": {
        "label": "Locked into a contract",
        "en": ["under contract", "locked into a contract", "contract runs until"],
        "nl": ["contract loopt nog", "vast aan een contract", "contract tot"],
        "de": ["vertrag lauft noch", "vertraglich gebunden", "vertrag bis"],
        "fr": ["sous contrat", "contrat jusqu", "lie par un contrat"],
    },
    "sustainability": {
        "label": "Sustainability or certification",
        "en": ["palm oil", "sustainability certificate", "carbon footprint", "rspo"],
        "nl": ["palmolie", "duurzaamheidscertificaat", "co2 voetafdruk"],
        "de": ["palmol", "nachhaltigkeitszertifikat", "co2 bilanz"],
        "fr": ["huile de palme", "certificat durable", "empreinte carbone"],
    },
    "availability": {
        "label": "Out of stock",
        "en": ["out of stock", "not available", "backorder", "stock shortage"],
        "nl": ["niet op voorraad", "uitverkocht", "niet leverbaar"],
        "de": ["nicht lieferbar", "ausverkauft", "nicht auf lager"],
        "fr": ["rupture de stock", "pas disponible", "en rupture"],
    },
}


def slug(name):
    return "".join(c for c in name.lower() if c.isalnum())


def signals():
    """All signal ids in a fixed order, with kind and display label."""
    out = []
    for name, _ in PRODUCTS:
        out.append({"id": "product:" + slug(name), "kind": "product", "label": name})
    for name, _ in COMPETITORS:
        out.append({"id": "competitor:" + slug(name), "kind": "competitor", "label": name})
    for key, spec in OBJECTIONS.items():
        out.append({"id": "objection:" + key, "kind": "objection", "label": spec["label"]})
    return out


def name_aliases():
    """signal id -> list of (alias, lang or '*') for products and competitors."""
    out = {}
    for kind, table in (("product", PRODUCTS), ("competitor", COMPETITORS)):
        for name, local in table:
            sid = kind + ":" + slug(name)
            al = [(name, "*")]
            for lang, names in local.items():
                al += [(n, lang) for n in names]
            out[sid] = al
    return out


# Ordinary bakery words that look like brand names. The canonicalizer must not turn these into signals.
COMMON_WORDS = [
    "brioche", "ciabatta", "croissant", "vanille", "vanilla", "glazuur", "glasur", "glacage", "crust", "korst",
    "kruste", "croute", "levain", "sesam", "sesame", "spelt", "dinkel", "epeautre", "fibre", "fiber", "vezel",
    "ballaststoff", "tartelette", "taartje", "creme", "frucht", "fruit", "noisette", "hazelnoot", "haselnuss",
    "butter", "boter", "beurre", "hafer", "haver", "avoine", "korn", "graan", "grain", "mehl", "meel", "farine",
    "flour", "dough", "deeg", "teig", "pate", "patisserie", "bakery", "bakkerij", "backerei", "boulangerie",
    "panettone", "stollen", "kerstbrood", "volkoren", "vollkorn", "complet", "wholemeal", "rustic", "rustiek",
    "honing", "honig", "miel", "honey", "protein", "proteine", "vitamin", "winter", "sommer", "zomer", "summer",
]
