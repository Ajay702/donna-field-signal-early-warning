"""Synthetic field-sales org with planted ground truth.

Three years of weekly visits (two years of history and one held-out evaluation year) for 4 regions and 60 reps.
Each (signal, region) series follows the simulation design of Noufaily et al. (2013): a negative-binomial count
whose mean has a trend and annual seasonality, with outbreaks of k standard deviations spread over a few weeks.
Here the mean is also proportional to the number of visits, because a region with more reps writes more notes.

Every mention is placed on a real visit and rendered into a templated EN/NL/DE/FR note with speech-to-text noise,
so the detector downstream only sees text, like Donna would.

Planted in the evaluation year:
  events  - product demand surges, competitors entering one region, rising objections
  traps   - a region doubling its headcount, a rep repeating one account, seasonal peaks
"""
import math
import random

from . import catalog, textnoise

WEEKS = 156
EVAL_START = 104
YEAR = 52.18


def week_label(t):
    """Week index -> ISO-like label. Week 0 is the first week of 2024."""
    return f"{2024 + t // 52}-W{t % 52 + 1:02d}"


def _poisson(rng, lam):
    if lam <= 0:
        return 0
    if lam > 60:
        return max(0, int(round(rng.gauss(lam, math.sqrt(lam)))))
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1


def _negbin(rng, mu, phi):
    """Negative binomial with mean mu and variance phi * mu (gamma-Poisson mixture)."""
    if mu <= 0:
        return 0
    if phi <= 1.0001:
        return _poisson(rng, mu)
    shape = mu / (phi - 1)
    return _poisson(rng, rng.gammavariate(shape, phi - 1))


def _gauss_bump(t, centre, sd):
    d = (t % YEAR) - centre
    d = min(abs(d), YEAR - abs(d))
    return math.exp(-d * d / (2 * sd * sd))


# ---------------------------------------------------------------- notes
ROLES = {
    "en": ["the owner", "the head baker", "the buyer", "the production manager"],
    "nl": ["de eigenaar", "de chef-bakker", "de inkoper", "de productieleider"],
    "de": ["dem Inhaber", "dem Backstubenleiter", "der Einkäuferin", "dem Produktionsleiter"],
    "fr": ["le patron", "le chef boulanger", "l'acheteuse", "le responsable production"],
}
SURNAMES = {
    "en": ["Hartley", "Bennett", "Doyle", "Murphy", "Ashworth", "Kendall", "Price", "Walsh", "Fenwick", "Holt"],
    "nl": ["De Vries", "Bakker", "Visser", "Smits", "Mulder", "De Molen", "Jansen", "Van Dam", "Kok", "Brouwer"],
    "de": ["Huber", "Wagner", "Brandl", "Maier", "Gruber", "Hofmann", "Lechner", "Ostler", "Pichler", "Seidl"],
    "fr": ["Lefevre", "Dubois", "Lambert", "Renard", "Moreau", "Collard", "Delvaux", "Masson", "Henrard", "Gilson"],
}
TOWNS = {
    "en": ["Leeds", "Cork", "Bristol", "York", "Galway", "Derby", "Bath", "Hull"],
    "nl": ["Delft", "Leiden", "Gouda", "Haarlem", "Utrecht", "Zoetermeer", "Alphen", "Woerden"],
    "de": ["Landshut", "Rosenheim", "Passau", "Erding", "Freising", "Dachau", "Kempten", "Bamberg"],
    "fr": ["Namur", "Liege", "Mons", "Charleroi", "Arlon", "Wavre", "Dinant", "Huy"],
}
SHOP = {"en": "{s}'s Bakehouse ({t})", "nl": "Bakkerij {s} ({t})", "de": "Bäckerei {s} ({t})",
        "fr": "Boulangerie {s} ({t})"}

OPEN = {
    "en": ["Visited {a} this morning, spoke with {r}.", "Quick stop at {a}, met {r}.", "Call at {a} with {r}."],
    "nl": ["Vanochtend bij {a} geweest, gesproken met {r}.", "Kort langs bij {a}, {r} gesproken.",
           "Bezoek aan {a} met {r}."],
    "de": ["Heute früh bei {a}, Gespräch mit {r}.", "Kurzer Besuch bei {a}, mit {r} gesprochen.",
           "Termin bei {a} mit {r}."],
    "fr": ["Visite chez {a} ce matin, vu {r}.", "Passage rapide chez {a}, rencontre avec {r}.",
           "Rendez-vous chez {a} avec {r}."],
}
PRODUCT = {
    "en": ["They want to trial {x} for the weekend range.", "Asked for samples of {x}.",
           "Interest in {x} is up, they want a quote for two pallets.", "Reorder of {x} planned for next month.",
           "They asked if {x} works in their new line."],
    "nl": ["Ze willen {x} testen voor het weekendassortiment.", "Vroeg om stalen van {x}.",
           "Interesse in {x}, ze willen een offerte voor twee pallets.", "Nabestelling {x} gepland voor volgende maand.",
           "Vraag of {x} past in hun nieuwe lijn."],
    "de": ["Sie wollen {x} für das Wochenendsortiment testen.", "Muster von {x} angefragt.",
           "Großes Interesse an {x}, Angebot für zwei Paletten gewünscht.", "Nachbestellung {x} für nächsten Monat geplant.",
           "Frage, ob {x} in die neue Linie passt."],
    "fr": ["Ils veulent tester {x} pour la gamme du week-end.", "Demande d'échantillons de {x}.",
           "Intérêt pour {x}, ils veulent un devis pour deux palettes.", "Recommande de {x} prévue le mois prochain.",
           "Ils demandent si {x} convient à leur nouvelle ligne."],
}
COMPETITOR = {
    "en": ["{x} was in last week with an offer.", "They buy part of their range from {x}.",
           "The {x} rep now visits them every two weeks.", "Heard {x} is pitching them a full switch."],
    "nl": ["{x} is vorige week langs geweest met een aanbod.", "Ze kopen een deel van hun assortiment bij {x}.",
           "De vertegenwoordiger van {x} komt nu om de twee weken.", "{x} probeert ze volledig over te halen."],
    "de": ["{x} war letzte Woche mit einem Angebot da.", "Ein Teil des Sortiments kommt von {x}.",
           "Der Außendienst von {x} kommt jetzt alle zwei Wochen.", "{x} will sie komplett abwerben."],
    "fr": ["{x} est passé la semaine dernière avec une offre.", "Ils achètent une partie de leur gamme chez {x}.",
           "Le commercial de {x} passe maintenant toutes les deux semaines.", "{x} essaie de les faire changer."],
}
OBJ_FRAME = {
    "en": ["Main pushback: {x}.", "They said {x}.", "Concern raised: {x}."],
    "nl": ["Belangrijkste bezwaar: {x}.", "Ze zeiden {x}.", "Opmerking: {x}."],
    "de": ["Haupteinwand: {x}.", "Sie meinten, {x}.", "Kritikpunkt: {x}."],
    "fr": ["Principale objection : {x}.", "Ils ont dit {x}.", "Remarque : {x}."],
}
# Paraphrases the canonicalizer's phrase table does not contain: real misses for the extraction F1.
OBJ_EXTRA = {
    "price": {"en": ["it costs more than they want to pay"], "nl": ["het kost meer dan ze willen betalen"],
              "de": ["das kostet mehr als sie zahlen wollen"], "fr": ["ça coûte plus que ce qu'ils veulent payer"]},
    "lead_time": {"en": ["the truck keeps arriving after the morning bake"],
                  "nl": ["de vrachtwagen komt steeds na het bakken"]},
}
FILLER = {
    "en": ["Shop was busy, short visit.", "Follow up next week with the brochure.",
           "They are renovating the shop floor in spring.", "Discussed their {w} production, no decision yet.",
           "Owner is happy with the service overall.", "They are short two bakers this month.",
           "Their {w} sells well on Saturdays."],
    "nl": ["Druk in de winkel, kort bezoek.", "Volgende week opvolgen met de brochure.",
           "Ze verbouwen de winkel in het voorjaar.", "Gesproken over hun {w} productie, nog geen besluit.",
           "Eigenaar is tevreden over de service.", "Ze komen twee bakkers tekort.",
           "Hun {w} loopt goed op zaterdag."],
    "de": ["Laden war voll, kurzer Besuch.", "Nächste Woche mit Prospekt nachfassen.",
           "Im Frühjahr wird der Laden umgebaut.", "Über die {w} Produktion gesprochen, noch keine Entscheidung.",
           "Inhaber ist mit dem Service zufrieden.", "Es fehlen zwei Bäcker.", "Ihre {w} läuft samstags gut."],
    "fr": ["Magasin plein, visite courte.", "Relancer la semaine prochaine avec la brochure.",
           "Ils rénovent le magasin au printemps.", "Discussion sur leur production de {w}, pas encore de décision.",
           "Le patron est content du service.", "Il leur manque deux boulangers.",
           "Leur {w} se vend bien le samedi."],
}
FILLER_WORDS = ["brioche", "ciabatta", "croissant", "vanille", "levain", "spelt", "stollen", "panettone",
                "sesam", "tartelette", "volkoren", "vollkorn", "glazuur", "creme", "noisette", "korst"]
CODE_SWITCH = ["Need to send the follow-up deck.", "Pricing sheet to follow.", "Good meeting overall, next step is a tasting."]


def _surface(sig, lang, aliases, rng):
    kind, key = sig.split(":", 1)
    if kind == "objection":
        spec = catalog.OBJECTIONS[key]
        extra = OBJ_EXTRA.get(key, {}).get(lang, [])
        if extra and rng.random() < 0.12:
            return rng.choice(extra), "objection"
        lang_use = "en" if rng.random() < 0.08 else lang  # code-switching
        return rng.choice(spec[lang_use]), "objection"
    names = [a for a, l in aliases[sig] if l in ("*", lang)]
    local = [a for a, l in aliases[sig] if l == lang]
    name = rng.choice(local) if local and rng.random() < 0.5 else (names[-1] if len(names) > 1 and rng.random() < 0.5 else names[0])
    return textnoise.garble(name, rng), kind


def render_note(visit, signals_here, lang, acc_name, rng, aliases, verbose=False):
    parts = [rng.choice(OPEN[lang]).format(a=acc_name, r=rng.choice(ROLES[lang]))]
    sigs = list(signals_here)
    rng.shuffle(sigs)
    for s in sigs:
        text, kind = _surface(s, lang, aliases, rng)
        tl = "en" if rng.random() < 0.1 else lang
        if kind == "product":
            parts.append(rng.choice(PRODUCT[tl]).format(x=text))
        elif kind == "competitor":
            parts.append(rng.choice(COMPETITOR[tl]).format(x=text))
        else:
            parts.append(rng.choice(OBJ_FRAME[lang]).format(x=text))
    for _ in range(rng.randint(1, 3) + (4 if verbose else 0)):
        parts.append(rng.choice(FILLER[lang]).format(w=rng.choice(FILLER_WORDS)))
    if lang != "en" and rng.random() < 0.15:
        parts.append(rng.choice(CODE_SWITCH))
    head, rest = parts[0], parts[1:]
    rng.shuffle(rest)
    return textnoise.strip_accents_sometimes(" ".join([head] + rest), rng)


# ---------------------------------------------------------------- org
def generate(seed=7, reps_per_region=15, visits_per_rep=6.0, accounts_per_rep=30):
    rng = random.Random(seed)
    sigs = catalog.signals()
    sig_ids = [s["id"] for s in sigs]
    aliases = catalog.name_aliases()

    traps = {
        "headcount": {"region": "de", "week": EVAL_START + 18, "new_reps": reps_per_region,
                      "label": "Bavaria doubles its field team"},
        "repeat_rep": {"region": "nl", "rep": "nl-03", "signal": "product:vanidor", "start": EVAL_START + 30,
                       "weeks": 8, "per_week": 5, "label": "One rep logs the same account five times a week"},
        "seasonal": {"signals": ["product:winterkrans", "product:zomerfris"],
                     "label": "Seasonal peaks (December and summer products)"},
    }

    # reps and accounts
    reps, accounts = [], {}
    for r in catalog.REGION_IDS:
        lang = catalog.REGIONS[r]["lang"]
        n_total = reps_per_region + (traps["headcount"]["new_reps"] if r == traps["headcount"]["region"] else 0)
        for i in range(n_total):
            start = 0 if i < reps_per_region else traps["headcount"]["week"]
            rid = f"{r}-{i + 1:02d}"
            book = []
            for j in range(accounts_per_rep):
                aid = f"{rid}-a{j + 1:02d}"
                accounts[aid] = {"region": r, "name": SHOP[lang].format(
                    s=rng.choice(SURNAMES[lang]), t=rng.choice(TOWNS[lang]))}
                book.append(aid)
            reps.append({"id": rid, "region": r, "start": start, "accounts": book})

    # visits
    visits = []  # (week, region, rep, account)
    by_rw = {}
    for t in range(WEEKS):
        wk = t % 52
        factor = 0.4 if wk in (51, 0) else (0.75 if wk in (30, 31) else 1.0)
        for rep in reps:
            if t < rep["start"]:
                continue
            for _ in range(_poisson(rng, visits_per_rep * factor)):
                v = len(visits)
                visits.append((t, rep["region"], rep["id"], rng.choice(rep["accounts"])))
                by_rw.setdefault((rep["region"], t), []).append(v)

    # series parameters (Noufaily-style: trend, seasonality, dispersion)
    params = {}
    for i, s in enumerate(sigs):
        sid = s["id"]
        if s["kind"] == "product":
            base = 0.22 / (i + 1) ** 0.85
        elif s["kind"] == "competitor":
            base = 0.03
        else:
            base = {"price": 0.07, "lead_time": 0.04, "quality": 0.025, "contract": 0.03,
                    "sustainability": 0.02, "availability": 0.03}[sid.split(":")[1]]
        amp = rng.choice([0.0, 0.0, 0.15, 0.3])
        phase = rng.uniform(0, YEAR)
        for r in catalog.REGION_IDS:
            mult = math.exp(rng.gauss(0, 0.35))
            if s["kind"] == "competitor" and rng.random() < 0.3:
                mult = 0.03  # competitor barely present in this region
            params[(sid, r)] = {"rate": base * mult, "trend": rng.gauss(0, 0.08), "amp": amp, "phase": phase,
                                "phi": rng.choice([1.0, 1.5, 2.0, 2.5])}

    def season(sid, p, t):
        if sid == "product:winterkrans":
            return 1.9 * _gauss_bump(t, 49.5, 1.8)
        if sid == "product:zomerfris":
            return 1.1 * _gauss_bump(t, 28.0, 3.5)
        return p["amp"] * math.cos(2 * math.pi * (t - p["phase"]) / YEAR)

    def base_mean(sid, r, t):
        p = params[(sid, r)]
        n_vis = len(by_rw.get((r, t), []))
        return n_vis * p["rate"] * math.exp(p["trend"] * t / 52 + season(sid, p, t))

    # ---------------- planted events
    trap_series = {(traps["repeat_rep"]["signal"], traps["repeat_rep"]["region"])}
    trap_series |= {(s, r) for s in traps["seasonal"]["signals"] for r in catalog.REGION_IDS}
    events = []

    def surge(sid, r, start, dur, k, tag):
        p = params[(sid, r)]
        mu = sum(base_mean(sid, r, start + j) for j in range(dur)) / dur
        sd = math.sqrt(p["phi"] * max(mu, 0.3))
        total = _poisson(rng, k * sd * dur ** 0.5)
        peak = rng.randint(0, max(0, dur // 2))
        w = [1.0 / (1 + abs(j - peak)) for j in range(dur)]
        extra = [0] * dur
        for _ in range(total):
            extra[rng.choices(range(dur), weights=w)[0]] += 1
        events.append({"id": f"{tag}{len(events) + 1:02d}", "kind": "surge", "signal": sid, "region": r,
                       "start": start, "duration": dur, "k": k, "extra": extra, "eval": start >= EVAL_START})

    products = [s["id"] for s in sigs if s["kind"] == "product"]
    cand = [(s, r) for s in products for r in catalog.REGION_IDS if (s, r) not in trap_series]
    rng.shuffle(cand)
    hc = traps["headcount"]
    for sid, r in cand[:12]:  # history outbreaks, so the baseline must learn to ignore them
        surge(sid, r, rng.randint(20, EVAL_START - 12), rng.randint(2, 5), rng.choice([4, 6, 8, 10]), "H")
    ks = [2, 3, 4, 5, 6, 8, 10]
    n_eval = 0
    for sid, r in cand[12:]:
        if n_eval >= 42:
            break
        dur = rng.randint(2, 5)
        start = rng.randint(EVAL_START + 2, WEEKS - dur - 2)
        if r == hc["region"] and hc["week"] - 3 <= start <= hc["week"] + 10:
            continue
        surge(sid, r, start, dur, ks[n_eval % len(ks)], "S")
        n_eval += 1

    comp_absent = [(s, r) for (s, r), p in params.items() if s.startswith("competitor:") and p["rate"] < 0.002]
    rng.shuffle(comp_absent)
    used_regions = set()
    for sid, r in comp_absent:
        if len([e for e in events if e["kind"] == "entry"]) >= 3:
            break
        if r in used_regions:
            continue
        used_regions.add(r)
        start = rng.randint(EVAL_START + 6, EVAL_START + 36)
        events.append({"id": f"C{len(events) + 1:02d}", "kind": "entry", "signal": sid, "region": r,
                       "start": start, "duration": WEEKS - start, "target_rate": 0.045, "ramp": 4, "eval": True})
    for sid, r, start, top, ramp in (("objection:price", "fr", EVAL_START + 14, 2.2, 10),
                                     ("objection:lead_time", "en", EVAL_START + 26, 2.6, 8)):
        events.append({"id": f"O{len(events) + 1:02d}", "kind": "rise", "signal": sid, "region": r,
                       "start": start, "duration": WEEKS - start, "top": top, "ramp": ramp, "eval": True})

    def event_extra(sid, r, t):
        """Mentions added on top of the baseline by planted events (expected value for ramps, drawn for surges)."""
        extra_fixed, mult, add_rate = 0, 1.0, 0.0
        for e in events:
            if e["signal"] != sid or e["region"] != r or not (e["start"] <= t < e["start"] + e["duration"]):
                continue
            j = t - e["start"]
            if e["kind"] == "surge":
                extra_fixed += e["extra"][j]
            elif e["kind"] == "entry":
                add_rate += e["target_rate"] * min(1.0, (j + 1) / e["ramp"])
            else:
                mult *= 1 + (e["top"] - 1) * min(1.0, (j + 1) / e["ramp"])
        return extra_fixed, mult, add_rate

    # ---------------- mentions
    gold = [set() for _ in visits]
    for sid in sig_ids:
        for r in catalog.REGION_IDS:
            p = params[(sid, r)]
            for t in range(WEEKS):
                vis = by_rw.get((r, t), [])
                if not vis:
                    continue
                extra_fixed, mult, add_rate = event_extra(sid, r, t)
                mu = base_mean(sid, r, t) * mult + add_rate * len(vis)
                y = _negbin(rng, mu, p["phi"]) + extra_fixed
                for v in rng.sample(vis, min(y, len(vis))):
                    gold[v].add(sid)

    # repeat-account trap: extra visits by one rep to one account, each logging the same product
    rr = traps["repeat_rep"]
    rep = next(x for x in reps if x["id"] == rr["rep"])
    rr["account"] = rep["accounts"][0]
    verbose_visits = set()
    for t in range(rr["start"], rr["start"] + rr["weeks"]):
        for _ in range(rr["per_week"]):
            visits.append((t, rr["region"], rr["rep"], rr["account"]))
            gold.append({rr["signal"]})
            verbose_visits.add(len(visits) - 1)

    # ---------------- notes
    notes = []
    for v, (t, r, rid, aid) in enumerate(visits):
        lang = catalog.REGIONS[r]["lang"]
        notes.append(render_note(v, sorted(gold[v]), lang, accounts[aid]["name"], rng, aliases,
                                 verbose=v in verbose_visits))

    return {
        "seed": seed, "weeks": WEEKS, "eval_start": EVAL_START, "signals": sigs, "regions": catalog.REGIONS,
        "reps": reps, "accounts": accounts, "visits": visits, "notes": notes, "gold": [frozenset(g) for g in gold],
        "events": events, "traps": traps, "trap_series": sorted(trap_series),
    }


if __name__ == "__main__":
    import time
    t0 = time.time()
    org = generate()
    print(len(org["visits"]), "visits", round(time.time() - t0, 1), "s")
    print(sum(len(g) for g in org["gold"]), "mentions")
    for i in (5, 500, 20000, 40000):
        print(org["notes"][i], "|", sorted(org["gold"][i]))
    print(len([e for e in org["events"] if e["eval"]]), "eval events")
