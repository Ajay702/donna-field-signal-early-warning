import math
import random
import unittest

from field_signals import aggregate, baselines, canonicalize, catalog, detector, glm, textnoise


class TestGLM(unittest.TestCase):
    def test_poisson_irls_recovers_rate_and_trend(self):
        rng = random.Random(1)
        ts = list(range(200))
        X = [[1.0, t / 52] for t in ts]
        off = [math.log(50)] * len(ts)
        true = [-2.0, 0.3]
        y = []
        for x in X:
            lam = math.exp(true[0] + true[1] * x[1] + off[0])
            k, L, p = 0, math.exp(-lam), 1.0
            while True:
                p *= rng.random()
                if p <= L:
                    break
                k += 1
            y.append(k)
        f = glm.poisson_irls(X, y, off)
        self.assertAlmostEqual(f.beta[0], true[0], delta=0.1)
        self.assertAlmostEqual(f.beta[1], true[1], delta=0.1)
        self.assertLess(f.phi, 1.4)

    def test_upper_tail_poisson_and_nb(self):
        # P(Y >= 0) = 1; Poisson(2): P(Y >= 3) = 1 - e^-2 (1 + 2 + 2)
        self.assertEqual(glm.upper_tail(0, 2.0, 2.0), 1.0)
        self.assertAlmostEqual(glm.upper_tail(3, 2.0, 2.0), 1 - math.exp(-2) * 5, places=9)
        # overdispersion makes the tail heavier
        self.assertGreater(glm.upper_tail(10, 2.0, 6.0), glm.upper_tail(10, 2.0, 2.0) * 10)

    def test_nb_tail_matches_simulation(self):
        rng = random.Random(3)
        mu, phi = 2.5, 2.0
        n, hits = 40000, 0
        for _ in range(n):
            lam = rng.gammavariate(mu / (phi - 1), phi - 1)
            k, L, p = 0, math.exp(-lam), 1.0
            while True:
                p *= rng.random()
                if p <= L:
                    break
                k += 1
            hits += k >= 8
        self.assertAlmostEqual(hits / n, glm.upper_tail(8, mu, phi * mu), delta=0.004)

    def test_benjamini_hochberg(self):
        q = glm.benjamini_hochberg([0.01, 0.04, 0.03, 0.5])
        self.assertAlmostEqual(q[0], 0.04)
        self.assertAlmostEqual(q[2], 0.04 * 4 / 3, places=9)
        self.assertAlmostEqual(q[1], 0.04 * 4 / 3, places=9)
        self.assertEqual(q[3], 0.5)
        self.assertTrue(all(a <= 1 for a in q))


class TestCanonicalizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = canonicalize.Canonicalizer(tau=0.75)

    def test_fold_keeps_length(self):
        s = "Bäckerei Größe: Crème brûlée!"
        self.assertEqual(len(canonicalize.fold(s)), len(s))
        self.assertEqual(canonicalize.fold("Café"), "cafe")

    def test_exact_split_and_misheard(self):
        self.assertEqual(self.c.signals("Asked for samples of Korvanta."), {"product:korvanta"})
        self.assertEqual(self.c.signals("Nabestelling butter wijk gepland."), {"product:butterwijk"})
        self.assertEqual(self.c.signals("Muster von Kohrvahnta angefragt."), {"product:korvanta"})
        self.assertEqual(self.c.signals("mehlhos war da"), {"competitor:mehlhausgroup"})

    def test_language_aliases_and_objections(self):
        self.assertEqual(self.c.signals("Ils veulent la Couronne d'hiver."), {"product:winterkrans"})
        self.assertEqual(self.c.signals("Kritikpunkt: Preis ist zu hoch."), {"objection:price"})
        self.assertEqual(self.c.signals("Principale objection : rupture de stock."), {"objection:availability"})

    def test_common_words_are_not_brands(self):
        self.assertEqual(self.c.signals("Their brioche and ciabatta sell well. Il leur manque deux boulangers."),
                         frozenset())

    def test_abstains_on_unrelated_words(self):
        self.assertEqual(self.c.signals("Discussed the renovation and staffing plans."), frozenset())

    def test_excerpt_offsets(self):
        text = "Quick stop. They want to trial Fermadohro for the weekend range."
        m = self.c.extract(text)[0]
        self.assertEqual(text[m["start"]:m["end"]], "Fermadohro")
        self.assertEqual(m["signal"], "product:fermadoro")

    def test_garbled_names_mostly_resolve(self):
        rng = random.Random(5)
        names = [(n, "product:" + catalog.slug(n)) for n, _ in catalog.PRODUCTS]
        ok = total = 0
        for _ in range(400):
            name, sid = rng.choice(names)
            total += 1
            ok += sid in self.c.signals(f"They asked about {textnoise.garble(name, rng)} today.")
        self.assertGreater(ok / total, 0.95)


class TestAggregate(unittest.TestCase):
    def test_dedupe_one_count_per_account_and_window(self):
        visits = [(0, "nl", "r1", "a1"), (0, "nl", "r1", "a1"), (1, "nl", "r1", "a1"), (3, "nl", "r1", "a1"),
                  (4, "nl", "r1", "a1"), (1, "nl", "r1", "a2")]
        sigs = [{"x"}] * len(visits)
        agg = aggregate.aggregate(visits, sigs, 6, ["nl"], ["x"])
        self.assertEqual(agg["raw"][("x", "nl")], [2, 2, 0, 1, 1, 0])
        self.assertEqual(agg["dedup"][("x", "nl")], [1, 1, 0, 0, 1, 0])  # a1 at 0 and 4, a2 at 1
        self.assertEqual(agg["accounts"]["nl"], [1, 2, 0, 1, 1, 0])


class TestDetector(unittest.TestCase):
    def _series(self, seed, weeks=156, rate=0.05, expo=None, spike=None):
        rng = random.Random(seed)
        expo = expo or [100] * weeks
        y = []
        for t in range(weeks):
            lam = rate * expo[t] * (1 + 0.3 * math.cos(2 * math.pi * t / 52.18))
            if spike and t == spike[0]:
                lam += spike[1]
            k, L, p = 0, math.exp(-lam), 1.0
            while True:
                p *= rng.random()
                if p <= L:
                    break
                k += 1
            y.append(k)
        return y, expo

    def test_flags_a_spike_and_not_the_rest(self):
        y, e = self._series(1, spike=(130, 25))
        out = detector.detect_signal("s", {"r": y}, {"r": e}, range(104, 156), detector.Config())["r"]
        self.assertLess(out[130][3], 1e-5)
        quiet = [v[3] for t, v in out.items() if t not in (130, 131)]
        self.assertGreater(min(quiet), 1e-4)

    def test_exposure_offset_absorbs_headcount(self):
        expo = [100] * 120 + [200] * 36
        y, e = self._series(2, expo=expo, rate=0.1)
        on = detector.detect_signal("s", {"r": y}, {"r": e}, range(118, 130), detector.Config())["r"]
        off = detector.detect_signal("s", {"r": y}, {"r": [1] * 156}, range(118, 130),
                                     detector.Config(exposure=False))["r"]
        self.assertGreater(min(v[3] for v in on.values()), 1e-3)
        self.assertLess(min(v[3] for v in off.values()), 1e-3)

    def test_pooled_path_for_sparse_series(self):
        counts = {r: self._series(i, rate=0.003)[0] for i, r in enumerate("abcd")}
        expo = {r: [100] * 156 for r in "abcd"}
        out = detector.detect_signal("s", counts, expo, [140], detector.Config())
        self.assertTrue(all(out[r][140][4] == "pooled" for r in "abcd"))

    def test_bh_alerts(self):
        pred = {("s", "r"): {10: (8, 1.0, 1.2, 1e-6, "glm")}, ("t", "r"): {10: (2, 1.0, 1.0, 0.3, "glm")}}
        alerts, q = detector.alerts_from(pred, [10], 0.1, 3)
        self.assertEqual(list(alerts), [("s", "r", 10)])


class TestBaselines(unittest.TestCase):
    def test_wow_and_z(self):
        c = [2] * 10 + [6]
        self.assertEqual(baselines.wow_scores(c, [10])[10], 3.0)
        self.assertGreater(baselines.z_scores(c, [10])[10], 3.0)
        self.assertEqual(baselines.wow_scores([0, 2], [1])[1], 0.0)


if __name__ == "__main__":
    unittest.main()
