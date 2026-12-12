"""End-to-end evaluation on the held-out year, and the data behind the HTML report.

    python3 -m field_signals.evaluate            # full run, writes results/metrics.json and results/report.json
    python3 -m field_signals.evaluate --check    # same, then asserts the target margins (used by check_cmd)
    python3 -m field_signals.evaluate --tune     # the settings sweep on the development org (seed 11)

Orgs come from the same generator with different seeds. Development orgs (seeds 11-13) were used to choose the
canonicalizer threshold and the detector settings. Every reported number comes from fresh test orgs (seeds 101-104)
that no setting was tuned on; seed 101 is the one shown in the report. Each org's third year is held out.
"""
import argparse
import json
import math
import os
import random
import statistics
import sys
import time

from . import aggregate, baselines, canonicalize, catalog, detector, generator, glm

DEV_SEED, TEST_SEED = 11, 101
DEV_SEEDS = [11, 12, 13]
REPLICATE_SEEDS = [101, 102, 103, 104]
TARGET_FA = 2.0  # false alerts per 1,000 series-weeks
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- stats helpers
def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = (len(xs) - 1) * q
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


# ---------------------------------------------------------------- ground truth
class Truth:
    def __init__(self, org):
        self.ew = list(range(org["eval_start"], org["weeks"]))
        self.events = [e for e in org["events"] if e["eval"]]
        self.true_cells, self.detect_cells = {}, {}
        for e in self.events:
            sustained = e["kind"] in ("entry", "rise")
            d_end = e["start"] + (11 if sustained else e["duration"])
            t_end = org["weeks"] - 1 if sustained else e["start"] + e["duration"] + 1
            for t in range(e["start"], d_end + 1):
                self.detect_cells[(e["signal"], e["region"], t)] = e["id"]
            for t in range(e["start"], t_end + 1):
                self.true_cells[(e["signal"], e["region"], t)] = e["id"]
        tr = org["traps"]
        self.trap_cells = {"headcount": set(), "repeat_rep": set(), "seasonal": set()}
        hc = tr["headcount"]
        for s in [x["id"] for x in org["signals"]]:
            for t in range(hc["week"], hc["week"] + 14):
                self.trap_cells["headcount"].add((s, hc["region"], t))
        rr = tr["repeat_rep"]
        for t in range(rr["start"], rr["start"] + rr["weeks"] + 2):
            self.trap_cells["repeat_rep"].add((rr["signal"], rr["region"], t))
        for sid, centre, sd in (("product:winterkrans", 49.5, 1.8), ("product:zomerfris", 28.0, 3.5)):
            for t in self.ew:
                if generator._gauss_bump(t, centre, sd) > 0.15:
                    for r in catalog.REGION_IDS:
                        self.trap_cells["seasonal"].add((sid, r, t))
        for k in self.trap_cells:
            self.trap_cells[k] -= set(self.true_cells)
        self.n_series = len(org["signals"]) * len(catalog.REGION_IDS)
        self.series = [(s["id"], r) for s in org["signals"] for r in catalog.REGION_IDS]

    def score(self, alerts):
        """alerts: set of (sid, region, week). Returns per-event first detection and alert classification."""
        first = {}
        for a in sorted(alerts, key=lambda x: x[2]):
            eid = self.detect_cells.get(a)
            if eid and eid not in first:
                first[eid] = a[2]
        false = [a for a in alerts if a not in self.true_cells]
        return first, false

    def metrics(self, alerts, boot=1000, seed=0):
        first, false = self.score(alerts)
        n_ev = len(self.events)
        delays = [first[e["id"]] - e["start"] for e in self.events if e["id"] in first]
        n_cells = self.n_series * len(self.ew)
        fa_rate = 1000 * len(false) / n_cells
        rng = random.Random(seed)
        # bootstrap over series for the false-alert rate, over events for detection and delay
        fa_by_series = {}
        for s, r, _t in false:
            fa_by_series[(s, r)] = fa_by_series.get((s, r), 0) + 1
        fa_boot, delay_boot = [], []
        for _ in range(boot):
            ss = [self.series[rng.randrange(len(self.series))] for _ in self.series]
            fa_boot.append(1000 * sum(fa_by_series.get(x, 0) for x in ss) / n_cells)
            if delays:
                delay_boot.append(statistics.median(rng.choice(delays) for _ in delays))
        pod = wilson(len(first), n_ev)
        n_true = len(alerts) - len(false)
        prec = wilson(n_true, len(alerts)) if alerts else (float("nan"), 0, 1)
        traps = {k: sum(1 for a in alerts if a in cells) for k, cells in self.trap_cells.items()}
        by_kind, by_k = {}, {}
        for e in self.events:
            by_kind.setdefault(e["kind"], [0, 0])
            by_kind[e["kind"]][0] += e["id"] in first
            by_kind[e["kind"]][1] += 1
            if e["kind"] == "surge":
                by_k.setdefault(e["k"], [0, 0])
                by_k[e["k"]][0] += e["id"] in first
                by_k[e["k"]][1] += 1
        return {
            "alerts": len(alerts), "false_alerts": len(false), "events": n_ev, "detected": len(first),
            "pod": pod[0], "pod_ci": [pod[1], pod[2]],
            "fa_per_1000": fa_rate, "fa_ci": [pct(fa_boot, 0.025), pct(fa_boot, 0.975)],
            "precision": prec[0], "precision_ci": [prec[1], prec[2]],
            "median_delay": statistics.median(delays) if delays else None,
            "delay_ci": [pct(delay_boot, 0.025), pct(delay_boot, 0.975)] if delays else None,
            "trap_false_alerts": traps, "trap_total": sum(traps.values()),
            "by_kind": {k: v for k, v in sorted(by_kind.items())},
            "surge_by_k": {str(k): v for k, v in sorted(by_k.items())},
            "first": first,
        }


# ---------------------------------------------------------------- pipeline
def build(seed, tau, log=print):
    t0 = time.time()
    org = generator.generate(seed=seed)
    can = canonicalize.Canonicalizer(tau=tau)
    pred = [can.signals(n) for n in org["notes"]]
    log(f"  seed {seed}: {len(org['notes'])} notes generated and read in {time.time() - t0:.0f}s")
    sids = [s["id"] for s in org["signals"]]
    agg = aggregate.aggregate(org["visits"], pred, org["weeks"], catalog.REGION_IDS, sids)
    gold = aggregate.aggregate(org["visits"], org["gold"], org["weeks"], catalog.REGION_IDS, sids)
    return org, can, pred, agg, gold


def run_engine(agg, org, cfg, counts="dedup", exposure="accounts", workers=None):
    sids = [s["id"] for s in org["signals"]]
    ew = list(range(org["eval_start"], org["weeks"]))
    expo = agg[exposure] if cfg.exposure else {r: [1] * org["weeks"] for r in catalog.REGION_IDS}
    res = detector.run(agg[counts], expo, sids, catalog.REGION_IDS, ew, cfg, workers=workers)
    alerts, qv = detector.alerts_from(res, ew, cfg.alpha, cfg.min_count)
    return res, alerts, qv


def baseline_alerts(agg, truth, kind, threshold, min_count=3):
    out = set()
    for (s, r), counts in agg["raw"].items():
        sc = (baselines.wow_scores(counts, truth.ew, min_count) if kind == "wow"
              else baselines.z_scores(counts, truth.ew, 8, min_count))
        for t, v in sc.items():
            if v >= threshold:
                out.add((s, r, t))
    return out


def matched(truth, make, grid):
    """Best POD among settings whose false-alert rate is within the budget (tuned on the test year: generous)."""
    best = None
    for setting in grid:
        a = make(*setting)
        m = truth.metrics(a, boot=0)
        if m["fa_per_1000"] <= TARGET_FA and (best is None or (m["detected"], -m["fa_per_1000"]) > best[0]):
            best = ((m["detected"], -m["fa_per_1000"]), setting, a)
    return best


def tune_tau(dev_org, log=print):
    rng = random.Random(0)
    idx = rng.sample(range(len(dev_org["notes"])), 4000)
    can = canonicalize.Canonicalizer()
    rows = []
    for tau in (0.65, 0.7, 0.75, 0.8, 0.85, 0.9):
        f = canonicalize.prf([can.signals(dev_org["notes"][i], tau) for i in idx], [dev_org["gold"][i] for i in idx])
        rows.append((f["f1"], tau))
        log(f"  tau {tau}: F1 {f['f1']:.3f}")
    return max(rows)[1]


def extraction_report(org, pred):
    ew0 = org["eval_start"]
    out = {}
    for lang in ["all"] + catalog.LANGS:
        ids = [v for v, (t, r, _, _) in enumerate(org["visits"]) if t >= ew0
               and (lang == "all" or catalog.REGIONS[r]["lang"] == lang)]
        m = canonicalize.prf([pred[v] for v in ids], [org["gold"][v] for v in ids])
        m["notes"] = len(ids)
        out[lang] = m
    for kind in ("product", "competitor", "objection"):
        ids = [v for v, (t, *_rest) in enumerate(org["visits"]) if t >= ew0]
        p = [frozenset(s for s in pred[v] if s.startswith(kind)) for v in ids]
        g = [frozenset(s for s in org["gold"][v] if s.startswith(kind)) for v in ids]
        out["kind:" + kind] = canonicalize.prf(p, g)
    return out


def snippet(text, a, b, width=70):
    s, e = max(0, a - width), min(len(text), b + width)
    s = text.rfind(" ", 0, s + 1) + 1 if s > 0 else 0
    e2 = text.find(" ", e)
    e = len(text) if e2 < 0 else e2
    return {"pre": ("..." if s > 0 else "") + text[s:a], "hit": text[a:b], "post": text[b:e] + ("..." if e < len(text) else "")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    T0 = time.time()
    print("Development org (seed 11): canonicalizer threshold")
    dev_org = generator.generate(seed=DEV_SEED)
    tau = tune_tau(dev_org)
    print(f"  chosen tau = {tau}")

    if args.tune:
        builds = []
        for seed in DEV_SEEDS:
            o, _c, _p, a, _g = build(seed, tau)
            builds.append((o, a, Truth(o)))
        rows = []
        for pc in (0.0, 0.8, 0.95):
            for w in (1, 2, 3):
                for sw in (0, 2, 3):
                    c = detector.Config(phi_conf=pc, windows=w, season_window=sw)
                    det = ev = traps = 0
                    fa = []
                    for o, a, tr in builds:
                        _, al, _ = run_engine(a, o, c, workers=args.workers)
                        m = tr.metrics(set(al), boot=0)
                        det, ev, traps = det + m["detected"], ev + m["events"], traps + m["trap_total"]
                        fa.append(m["fa_per_1000"])
                    fam = sum(fa) / len(fa)
                    rows.append((pc, w, sw, det, ev, fam, traps))
                    print(f"  phi_conf {pc} windows {w} season_window {sw}: POD {det}/{ev}, mean FA/1000 {fam:.2f}, "
                          f"trap alerts {traps}", flush=True)
        ok = [r for r in rows if r[5] <= 1.0 and r[6] <= len(DEV_SEEDS)]
        best = max(ok, key=lambda r: (r[3], -r[6], -r[5]))
        print("Rule: mean dev FA/1000 <= 1.0 (half the target) and at most one trap alert per dev org, "
              f"then highest POD, ties to fewer trap alerts, then lower FA. Chosen: phi_conf {best[0]}, windows {best[1]}, season_window {best[2]}")
        return 0

    print(f"Test org (seed {TEST_SEED})")
    org, can, pred, agg, gold = build(TEST_SEED, tau)
    truth = Truth(org)
    cfg = detector.Config()
    t1 = time.time()
    res, alerts, qv = run_engine(agg, org, cfg, workers=args.workers)
    print(f"  engine: {len(alerts)} alerts in {time.time() - t1:.0f}s")
    A = set(alerts)

    methods = {}
    methods["engine"] = truth.metrics(A)
    wow_default = baseline_alerts(agg, truth, "wow", 1.5)
    z_default = baseline_alerts(agg, truth, "z", 3.0)
    methods["wow_default"] = truth.metrics(wow_default)
    methods["z_default"] = truth.metrics(z_default)
    wm = matched(truth, lambda th, mc: baseline_alerts(agg, truth, "wow", th, mc),
                 [(th, mc) for th in (1.5, 2, 3, 4, 6, 8, 12, math.inf) for mc in (3, 5, 8, 12, 20)])
    zm = matched(truth, lambda th, mc: baseline_alerts(agg, truth, "z", th, mc),
                 [(th, mc) for th in (3, 4, 5, 6, 8, 10, 15) for mc in (3, 5, 8, 12)])
    methods["wow_matched"] = truth.metrics(wm[2]) if wm else None
    methods["z_matched"] = truth.metrics(zm[2]) if zm else None
    settings = {"wow_default": "ratio >= 1.5, count >= 3", "z_default": "z >= 3 over the last 8 weeks, count >= 3",
                "wow_matched": f"ratio >= {wm[1][0]}, count >= {wm[1][1]}" if wm else None,
                "z_matched": f"z >= {zm[1][0]}, count >= {zm[1][1]}" if zm else None,
                "engine": f"BH q <= {cfg.alpha}, count >= {cfg.min_count}"}

    # paired bootstrap: engine POD minus each matched baseline's POD
    rng = random.Random(1)
    diffs = {}
    for name in ("wow_matched", "z_matched"):
        if not methods[name]:
            continue
        fe, fb = methods["engine"]["first"], methods[name]["first"]
        ids = [e["id"] for e in truth.events]
        boots = []
        for _ in range(2000):
            s = [rng.choice(ids) for _ in ids]
            boots.append((sum(i in fe for i in s) - sum(i in fb for i in s)) / len(s))
        d = (len(fe) - len(fb)) / len(ids)
        diffs[name] = {"diff": d, "ci": [pct(boots, 0.025), pct(boots, 0.975)]}

    # ablations: what each part of the engine buys
    ablations = {}
    from dataclasses import replace
    for name, c, counts, src in (
            ("no exposure offset", replace(cfg, exposure=False), "dedup", agg),
            ("no dedupe (raw mentions)", cfg, "raw", agg),
            ("no seasonal terms", replace(cfg, seasonal=False), "dedup", agg),
            ("no outbreak down-weighting", replace(cfg, reweight=False), "dedup", agg),
            ("no pooling for sparse series", replace(cfg, pool_sparse=False), "dedup", agg),
            ("dispersion point estimate", replace(cfg, phi_conf=0.0), "dedup", agg),
            ("no same-weeks-last-year factor", replace(cfg, season_window=0), "dedup", agg),
            ("one-week test only", replace(cfg, windows=1), "dedup", agg),
            ("perfect extraction (gold mentions)", cfg, "dedup", gold)):
        _, al, _ = run_engine(src, org, c, counts=counts, workers=args.workers)
        m = truth.metrics(set(al), boot=0)
        ablations[name] = {k: m[k] for k in ("detected", "events", "pod", "fa_per_1000", "precision",
                                              "median_delay", "trap_total", "alerts")}
        print(f"  ablation {name}: POD {m['detected']}/{m['events']}, FA {m['fa_per_1000']:.2f}, traps {m['trap_total']}")

    # null calibration of engine p-values (cells outside every event)
    nulls = [v[3] for (s, r), wk in res.items() for t, v in wk.items() if (s, r, t) not in truth.true_cells]
    calib = {str(th): sum(p <= th for p in nulls) / len(nulls) for th in (0.1, 0.01, 0.001, 0.0001)}

    # replication: the same pipeline on independent test orgs, so one lucky draw can't carry the result
    replicates = []
    for seed in REPLICATE_SEEDS:
        if seed == TEST_SEED:
            o2, a2, tr2 = org, agg, truth
        else:
            o2, _c, _p, a2, _g = build(seed, tau)
            tr2 = Truth(o2)
        _, al2, _ = run_engine(a2, o2, cfg, workers=args.workers)
        me = tr2.metrics(set(al2), boot=0)
        row = {"seed": seed, "engine_detected": me["detected"], "events": me["events"],
               "engine_fa": me["fa_per_1000"], "engine_traps": me["trap_total"], "engine_delay": me["median_delay"]}
        for kind in ("wow", "z"):
            grid = ([(th, mc) for th in (1.5, 2, 3, 4, 6, 8, 12, math.inf) for mc in (3, 5, 8, 12, 20)] if kind == "wow"
                    else [(th, mc) for th in (3, 4, 5, 6, 8, 10, 15) for mc in (3, 5, 8, 12)])
            bm = matched(tr2, lambda th, mc: baseline_alerts(a2, tr2, kind, th, mc), grid)
            row[kind + "_matched_detected"] = tr2.metrics(bm[2], boot=0)["detected"] if bm else 0
        replicates.append(row)
        print(f"  replicate seed {seed}: engine {row['engine_detected']}/{row['events']} FA {row['engine_fa']:.2f}, "
              f"wow {row['wow_matched_detected']}, z {row['z_matched_detected']}")
    n_ev = sum(r["events"] for r in replicates)
    pooled = {"events": n_ev, "engine_pod": wilson(sum(r["engine_detected"] for r in replicates), n_ev),
              "engine_fa": sum(r["engine_fa"] for r in replicates) / len(replicates),
              "wow_matched_pod": sum(r["wow_matched_detected"] for r in replicates) / n_ev,
              "z_matched_pod": sum(r["z_matched_detected"] for r in replicates) / n_ev,
              "engine_traps": sum(r["engine_traps"] for r in replicates)}

    extraction = extraction_report(org, pred)
    for m in methods.values():
        if m:
            m.pop("first", None)
    metrics = {
        "generated": time.strftime("%Y-%m-%d"), "seconds": round(time.time() - T0),
        "org": {"regions": len(catalog.REGION_IDS), "reps_start": 60, "reps_end": len(org["reps"]),
                "notes": len(org["notes"]), "mentions": sum(len(g) for g in org["gold"]),
                "signals": len(org["signals"]), "series": truth.n_series, "eval_weeks": len(truth.ew),
                "series_weeks": truth.n_series * len(truth.ew), "events": len(truth.events),
                "trap_cells": {k: len(v) for k, v in truth.trap_cells.items()}},
        "tau": tau, "config": cfg.as_dict(), "settings": settings,
        "methods": methods, "pod_difference": diffs, "ablations": ablations,
        "null_calibration": calib, "replicates": replicates, "replicates_pooled": pooled, "extraction": extraction, "target_fa_per_1000": TARGET_FA,
    }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)

    report = build_report(org, can, pred, agg, res, alerts, qv, truth, wow_default, z_default, metrics)
    with open(os.path.join(ROOT, "results", "report.json"), "w") as f:
        json.dump(report, f, separators=(",", ":"))
    from . import build as site
    site.main()
    print_summary(metrics)
    print(f"Done in {time.time() - T0:.0f}s")
    if args.check:
        return check(metrics)
    return 0


def print_summary(M):
    print("\n                    POD            FA/1000        precision  median delay  trap alerts")
    for name in ("engine", "wow_default", "z_default", "wow_matched", "z_matched"):
        m = M["methods"].get(name)
        if not m:
            print(f"  {name:16s} (no setting within budget)")
            continue
        print(f"  {name:16s} {m['detected']:2d}/{m['events']} {m['pod']:.2f}   {m['fa_per_1000']:6.2f}        "
              f"{m['precision']:.2f}       {m['median_delay']}            {m['trap_total']}")
    e = M["extraction"]["all"]
    print(f"  extraction F1 {e['f1']:.3f} (P {e['precision']:.3f}, R {e['recall']:.3f})")


def check(M):
    e, ms = M["methods"]["engine"], M["methods"]
    best_base = max((ms[k]["pod"] if ms.get(k) else 0.0) for k in ("wow_matched", "z_matched"))
    base_traps = min(ms["wow_default"]["trap_total"], ms["z_default"]["trap_total"])
    checks = [
        ("engine false alerts per 1,000 series-weeks <= 2", e["fa_per_1000"] <= 2.0),
        ("engine POD >= best matched-budget baseline + 15 points", e["pod"] >= best_base + 0.15),
        ("engine median detection delay <= 2 weeks", e["median_delay"] is not None and e["median_delay"] <= 2),
        ("engine trap false alerts <= 3", e["trap_total"] <= 3),
        ("default baselines fire on traps (>= 20 each)", base_traps >= 20),
        ("extraction F1 >= 0.95", M["extraction"]["all"]["f1"] >= 0.95),
        ("null p-values calibrated: P(p <= 0.001) <= 0.002", M["null_calibration"]["0.001"] <= 0.002),
    ]
    P = M["replicates_pooled"]
    checks += [
        ("4 test orgs: mean engine false alerts per 1,000 <= 2", P["engine_fa"] <= 2.0),
        ("4 test orgs: pooled engine POD >= best matched baseline + 15 points",
         P["engine_pod"][0] >= max(P["wow_matched_pod"], P["z_matched_pod"]) + 0.15),
        ("4 test orgs: engine trap alerts <= 2 per org", P["engine_traps"] <= 2 * len(M["replicates"])),
    ]
    ok = True
    print("\nChecks")
    for name, passed in checks:
        print(f"  [{'ok' if passed else 'FAIL'}] {name}")
        ok &= passed
    return 0 if ok else 1


# ---------------------------------------------------------------- report data
def build_report(org, can, pred, agg, res, alerts, qv, truth, wow_al, z_al, metrics):
    sig_label = {s["id"]: s["label"] for s in org["signals"]}
    sig_kind = {s["id"]: s["kind"] for s in org["signals"]}
    ew = truth.ew
    label = generator.week_label

    def excerpts(s, r, t, n=2):
        out = []
        vids = agg["support"].get((s, r, t), [])
        for v in vids[: n * 3]:
            text = org["notes"][v]
            hit = next((m for m in can.extract(text) if m["signal"] == s), None)
            if hit:
                acc = org["accounts"][org["visits"][v][3]]["name"]
                out.append({"account": acc, "rep": org["visits"][v][2], **snippet(text, hit["start"], hit["end"])})
            if len(out) >= n:
                break
        return out

    def series_view(s, r, t, back=14):
        pts = []
        for w in range(max(ew[0], t - back), min(ew[-1], t + 3) + 1):
            y, mu, var, p, _m = res[(s, r)][w]
            pts.append({"w": label(w), "y": y, "mu": round(mu, 2), "hi": glm.nb_quantile(0.975, mu, var),
                        "alert": (s, r, w) in alerts})
        return pts

    weeks = []
    for t in ew:
        eng = []
        for (s, r, w), q in alerts.items():
            if w != t:
                continue
            y, mu, var, p, method = res[(s, r)][t]
            eid = truth.true_cells.get((s, r, t))
            eng.append({"signal": s, "label": sig_label[s], "kind": sig_kind[s], "region": r,
                        "region_name": catalog.REGIONS[r]["name"], "y": y, "mu": round(mu, 1),
                        "ratio": round(y / max(mu, 0.1), 1), "q": q, "p": p, "method": method,
                        "planted": eid, "series": series_view(s, r, t), "notes": excerpts(s, r, t)})
        eng.sort(key=lambda a: a["q"])

        def naive(al):
            items = []
            for (s, r, w) in al:
                if w != t:
                    continue
                raw = agg["raw"][(s, r)]
                items.append({"label": sig_label[s], "region_name": catalog.REGIONS[r]["name"],
                              "y": raw[t], "prev": raw[t - 1], "planted": truth.true_cells.get((s, r, t)),
                              "trap": next((k for k, c in truth.trap_cells.items() if (s, r, t) in c), None)})
            items.sort(key=lambda a: -(a["y"] - a["prev"]))
            return {"n": len(items), "false": sum(1 for i in items if not i["planted"]), "top": items[:8]}
        weeks.append({"t": t, "label": label(t), "engine": eng, "wow": naive(wow_al), "z": naive(z_al)})

    # trap illustrations
    hc, rr = org["traps"]["headcount"], org["traps"]["repeat_rep"]
    de_raw = [sum(agg["raw"][(s["id"], "de")][t] for s in org["signals"]) for t in ew]
    de_exp = [agg["accounts"]["de"][t] for t in ew]
    trap_views = {
        "headcount": {"title": "Bavaria doubles its field team", "week": label(hc["week"]),
                      "raw": de_raw, "exposure": de_exp,
                      "wow": sum(1 for a in wow_al if a in truth.trap_cells["headcount"]),
                      "z": sum(1 for a in z_al if a in truth.trap_cells["headcount"]),
                      "engine": sum(1 for a in alerts if a in truth.trap_cells["headcount"])},
        "repeat_rep": {"title": "One rep logs one bakery five times a week", "week": label(rr["start"]),
                       "signal": sig_label[rr["signal"]], "account": org["accounts"][rr["account"]]["name"],
                       "raw": [agg["raw"][(rr["signal"], rr["region"])][t] for t in ew],
                       "dedup": [agg["dedup"][(rr["signal"], rr["region"])][t] for t in ew],
                       "wow": sum(1 for a in wow_al if a in truth.trap_cells["repeat_rep"]),
                       "z": sum(1 for a in z_al if a in truth.trap_cells["repeat_rep"]),
                       "engine": sum(1 for a in alerts if a in truth.trap_cells["repeat_rep"])},
        "seasonal": {"title": "Winterkrans sells every December", "signal": "Winterkrans",
                     "raw": [sum(agg["raw"][("product:winterkrans", r)][t] for r in catalog.REGION_IDS) for t in ew],
                     "history": [sum(agg["raw"][("product:winterkrans", r)][t] for r in catalog.REGION_IDS)
                                 for t in range(0, ew[0])],
                     "wow": sum(1 for a in wow_al if a in truth.trap_cells["seasonal"]),
                     "z": sum(1 for a in z_al if a in truth.trap_cells["seasonal"]),
                     "engine": sum(1 for a in alerts if a in truth.trap_cells["seasonal"])},
    }

    # one worked example note: German, with a garbled product, a competitor and an objection
    example = None
    for v, (t, r, rep, acc) in enumerate(org["visits"]):
        if r != "de" or t < ew[0]:
            continue
        g = org["gold"][v]
        kinds = {s.split(":")[0] for s in g}
        if kinds >= {"product", "competitor", "objection"} and pred[v] == g:
            ms = can.extract(org["notes"][v])
            names = [m for m in ms if not m["signal"].startswith("objection")]
            if any(" " in m["surface"] and m["score"] < 1.0 for m in names) and len(org["notes"][v]) < 330:
                example = {"text": org["notes"][v], "week": label(t), "rep": rep,
                           "account": org["accounts"][acc]["name"], "region": catalog.REGIONS[r]["name"],
                           "matches": [{**m, "label": sig_label[m["signal"]], "kind": sig_kind[m["signal"]]}
                                       for m in ms]}
                break

    misses = []
    first = truth.score(set(alerts))[0]
    for e in truth.events:
        if e["id"] in first:
            continue
        s, r = e["signal"], e["region"]
        wks = range(e["start"], min(ew[-1], e["start"] + (e["duration"] if e["kind"] == "surge" else 11)) + 1)
        best = min(wks, key=lambda w: qv.get((s, r, w), 1))
        y, mu, var, p, _ = res[(s, r)][best]
        misses.append({"id": e["id"], "kind": e["kind"], "label": sig_label[s], "region_name": catalog.REGIONS[r]["name"],
                       "start": label(e["start"]), "k": e.get("k"), "duration": e["duration"] if e["kind"] == "surge" else None,
                       "extra": sum(e.get("extra", [])), "best_q": qv.get((s, r, best), 1), "y": y, "mu": round(mu, 1)})
    misses.sort(key=lambda m: -(m["k"] or 99))

    detected = []
    for e in truth.events:
        if e["id"] in first:
            detected.append({"id": e["id"], "kind": e["kind"], "label": sig_label[e["signal"]],
                             "region_name": catalog.REGIONS[e["region"]]["name"], "start": label(e["start"]),
                             "found": label(first[e["id"]]), "delay": first[e["id"]] - e["start"], "k": e.get("k")})

    return {"metrics": metrics, "weeks": weeks, "traps": trap_views, "example": example, "misses": misses,
            "detected": detected, "week_labels": [label(t) for t in ew],
            "events": [{"id": e["id"], "kind": e["kind"], "label": sig_label[e["signal"]],
                        "region_name": catalog.REGIONS[e["region"]]["name"], "start": label(e["start"]),
                        "t": e["start"], "k": e.get("k")} for e in truth.events]}


if __name__ == "__main__":
    sys.exit(main())
