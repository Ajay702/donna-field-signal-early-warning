"""From note-level signal events to weekly counts per (signal, region), with visit volume as exposure.

Dedupe rule: an account counts at most once per signal in any 4-week window. A rep who logs the same bakery five
times a week, or a long note that names a product three times, adds one count, not fifteen.
Exposure: the number of distinct accounts visited in the region that week (the population the counts come from).
"""


def aggregate(visits, note_signals, weeks, regions, signal_ids, window=4):
    """visits: list of (week, region, rep, account); note_signals: list of sets of signal ids per visit.

    Returns dict with
      dedup[(sid, region)] -> list of weekly counts after dedupe
      raw[(sid, region)]   -> list of weekly mention counts (no dedupe)
      accounts[region]     -> distinct accounts visited per week (exposure)
      visits[region]       -> visits per week
      support[(sid, region, week)] -> visit ids that mentioned the signal that week
    """
    dedup = {(s, r): [0] * weeks for s in signal_ids for r in regions}
    raw = {(s, r): [0] * weeks for s in signal_ids for r in regions}
    acc_seen = {r: [set() for _ in range(weeks)] for r in regions}
    n_vis = {r: [0] * weeks for r in regions}
    support = {}
    per_acc = {}  # (account, sid) -> set of weeks
    for v, (t, r, _rep, acc) in enumerate(visits):
        acc_seen[r][t].add(acc)
        n_vis[r][t] += 1
        for s in note_signals[v]:
            raw[(s, r)][t] += 1
            per_acc.setdefault((acc, s, r), set()).add(t)
            support.setdefault((s, r, t), []).append(v)
    for (acc, s, r), wks in per_acc.items():
        last = None
        for t in sorted(wks):
            if last is None or t - last >= window:
                dedup[(s, r)][t] += 1
                last = t
    accounts = {r: [len(x) for x in acc_seen[r]] for r in regions}
    return {"dedup": dedup, "raw": raw, "accounts": accounts, "visits": n_vis, "support": support}
