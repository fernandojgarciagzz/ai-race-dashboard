"""
Turn raw source data into small, chart-ready JSON files for the static site.

Run:  python pipeline/build.py
Out:  site/data/*.json  (one file per chart + meta.json)

Design choices worth knowing
----------------------------
* All the thinking happens here, in Python. The website only draws what this
  script decides, so every number on the page can be traced back to a function
  in this file.
* Each chart is built independently. If one source breaks, its chart keeps
  yesterday's JSON, the others still update, and the script exits with an error
  so the GitHub Action fails and emails you.
* Every chart also gets its takeaway sentence computed from the data. The
  headline of each section is written by the data, not hard-coded, so it never
  goes stale.
"""

import json
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import sources  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "site" / "data"
TODAY = pd.Timestamp.now().normalize()

# Short, consistent lab names used everywhere on the site (colors are keyed on these).
ORG_NAMES = {
    "Google DeepMind": "Google", "Meta AI": "Meta", "Z.ai (Zhipu AI)": "Z.ai",
    "Mistral AI": "Mistral", "Moonshot": "Moonshot", "Alibaba": "Alibaba",
}
# OpenRouter author slug -> (lab name, country)
OPENROUTER_AUTHORS = {
    "openai": ("OpenAI", "US"), "anthropic": ("Anthropic", "US"), "google": ("Google", "US"),
    "meta": ("Meta", "US"), "meta-llama": ("Meta", "US"), "x-ai": ("xAI", "US"),
    "nvidia": ("NVIDIA", "US"), "mistralai": ("Mistral", "Other"),
    "deepseek": ("DeepSeek", "China"), "tencent": ("Tencent", "China"), "z-ai": ("Z.ai", "China"),
    "moonshotai": ("Moonshot", "China"), "minimax": ("MiniMax", "China"), "qwen": ("Alibaba", "China"),
    "stepfun": ("StepFun", "China"), "xiaomi": ("Xiaomi", "China"), "baidu": ("Baidu", "China"),
    "bytedance": ("ByteDance", "China"),
}
CHIP_COUNTRY = {"Nvidia": "US", "Google": "US", "AMD": "US", "Amazon": "US",
                "Huawei": "China", "Cambricon": "China"}
CHIP_NAMES = {"Nvidia": "NVIDIA", "Google": "Google TPU", "Amazon": "Amazon Trainium"}


def months_between(a: pd.Timestamp, b: pd.Timestamp) -> float:
    return round((b - a).days / 30.44, 1)


def fmt_months(m: float) -> str:
    return f"{m:.0f} month{'s' if round(m) != 1 else ''}"


def write(name: str, payload: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(payload, indent=1, default=str, allow_nan=False))


# ═════════════════════════════════════════════════════════════════════════════
# Charts 1-3: capability (Epoch Capabilities Index)
# ═════════════════════════════════════════════════════════════════════════════
def prep_eci(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.rename(columns={"Display name": "name", "Organization": "org_raw",
                             "Country (of organization)": "country_raw",
                             "Accessibility group": "access"}).copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "eci"])
    df["org"] = df["org_raw"].fillna("Unknown lab").map(lambda o: ORG_NAMES.get(o, o))
    df["country"] = df["country_raw"].map(
        lambda c: "US" if "United States" in str(c) else ("China" if "China" in str(c) else "Other"))
    return df.sort_values(["date", "eci"], ascending=[True, False]).reset_index(drop=True)


def records(df: pd.DataFrame) -> pd.DataFrame:
    """Models that beat every model released before them (new state of the art)."""
    best, rows = -np.inf, []
    for _, r in df.iterrows():
        if r["eci"] > best:
            best = r["eci"]
            rows.append(r)
    return pd.DataFrame(rows)


def build_frontier(df: pd.DataFrame) -> dict:
    """Chart 1 (hero): the record-setting models over time + the KPI strip."""
    # The first row is a "record" only because it is the oldest model in the
    # dataset, not because it beat anything, so we drop it.
    rec = records(df).iloc[1:]
    leader = df.loc[df["eci"].idxmax()]
    others = df[df["org"] != leader["org"]]
    runner = others.loc[others["eci"].idxmax()]
    tie = leader["eci_ci_low"] <= runner["eci_ci_high"]

    # When did the current leading lab take the top spot? Walk back through records
    # until we hit one set by a different lab.
    since = rec.iloc[-1]["date"]
    for _, r in rec.iloc[::-1].iterrows():
        if r["org"] != leader["org"]:
            break
        since = r["date"]

    labs_that_led = rec["org"].unique().tolist()
    gap = leader["eci"] - runner["eci"]
    if tie:
        headline = (f"{leader['org']} and {runner['org']} are statistically tied at the top: "
                    f"{leader['name']} leads {runner['name']} by {gap:.1f} points, inside the margin of error.")
    else:
        headline = (f"{leader['name']} ({leader['org']}) leads by {gap:.1f} points, "
                    f"a clear lead over {runner['org']}'s best.")

    return {
        "headline": headline,
        "kpis": {
            "leader": leader["name"], "leader_org": leader["org"], "leader_eci": round(leader["eci"], 1),
            "runner": runner["name"], "runner_org": runner["org"], "runner_eci": round(runner["eci"], 1),
            "gap": round(gap, 1), "tie": bool(tie),
            "days_in_lead": int((TODAY - since).days), "lead_since": since.strftime("%Y-%m-%d"),
            "labs_that_led": labs_that_led,
        },
        "records": [{"date": r["date"].strftime("%Y-%m-%d"), "name": r["name"], "org": r["org"],
                     "eci": round(r["eci"], 1)} for _, r in rec[rec["date"] >= "2023-01-01"].iterrows()],
        "all_models": [{"date": r["date"].strftime("%Y-%m-%d"), "name": r["name"], "org": r["org"],
                        "eci": round(r["eci"], 1)} for _, r in df[df["date"] >= "2023-01-01"].iterrows()],
        "today": TODAY.strftime("%Y-%m-%d"),
    }


def build_leaderboard(df: pd.DataFrame, n: int = 12) -> dict:
    """Chart 2: today's top models with their uncertainty ranges."""
    top = df.nlargest(n, "eci")
    leader = top.iloc[0]
    tied = top[top["eci_ci_high"] >= leader["eci_ci_low"]]
    labs = sorted(tied["org"].unique())
    headline = (f"{len(tied)} models from {len(labs)} labs ({', '.join(labs)}) are within the leader's margin of error. "
                f"At the top, the ranking is closer than it looks.")
    return {
        "headline": headline,
        "rows": [{"name": r["name"], "org": r["org"], "eci": round(r["eci"], 1),
                  "low": round(r["eci_ci_low"], 1), "high": round(r["eci_ci_high"], 1),
                  "open": r["access"] == "Open weights", "date": r["date"].strftime("%Y-%m-%d"),
                  "tied_with_leader": bool(r["eci_ci_high"] >= leader["eci_ci_low"])}
                 for _, r in top.iterrows()],
    }


def lag_series(df: pd.DataFrame, chaser_mask, leader_mask, start="2024-01-31") -> list[dict]:
    """
    How many months behind is the chaser group?
    At each month-end t: take the chaser's best score so far, then find the first
    date the leader group reached that score. Lag = t minus that date.
    This answers: "today's best open model matches what closed labs had X months ago."
    """
    chaser, leader = df[chaser_mask], df[leader_mask]
    leader_rec = records(leader)
    grid = list(pd.date_range(start, TODAY, freq="ME")) + [TODAY]
    out = []
    for t in grid:
        best = chaser[chaser["date"] <= t]
        if best.empty:
            continue
        b = best.loc[best["eci"].idxmax()]
        reached = leader_rec[leader_rec["eci"] >= b["eci"]]
        lag = months_between(reached.iloc[0]["date"], t) if not reached.empty else 0.0
        out.append({"date": t.strftime("%Y-%m-%d"), "months": max(lag, 0.0),
                    "chaser_best": b["name"], "chaser_eci": round(b["eci"], 1),
                    "chaser_org": b["org"], "chaser_country": b["country"]})
    return out


def build_gap(df: pd.DataFrame) -> dict:
    """Chart 3: how far open-weight models and Chinese labs trail the frontier."""
    open_lag = lag_series(df, df["access"] == "Open weights", df["access"] == "Closed weights")
    china_lag = lag_series(df, df["country"] == "China", df["country"] == "US")
    o = open_lag[-1]
    year_ago = [p for p in open_lag if p["date"] <= (TODAY - pd.DateOffset(years=1)).strftime("%Y-%m-%d")]
    trend = ""
    if year_ago:
        delta = o["months"] - year_ago[-1]["months"]
        trend = (" The gap is shrinking." if delta < -1 else
                 " The gap is growing." if delta > 1 else " The gap has held steady for a year.")
    # Who holds the open-weight lead? If it is almost always a Chinese lab, the
    # "open vs closed" race and the "China vs US" race are really the same race.
    last12 = open_lag[-13:-1] or open_lag
    chinese = sum(p["chaser_country"] == "China" for p in last12)
    same_race = (f" In {chinese} of the last {len(last12)} months the best open model was Chinese: "
                 f"the open-source race is the China race." if chinese >= len(last12) - 1 else "")
    headline = f"The best open model, {o['chaser_best']}, is {fmt_months(o['months'])} behind closed models.{same_race}"
    if not same_race:
        headline += trend
    return {"headline": headline, "open_vs_closed": open_lag, "china_vs_us": china_lag}


# ═════════════════════════════════════════════════════════════════════════════
# Chart 4: price of intelligence (ECI x OpenRouter list prices)
# ═════════════════════════════════════════════════════════════════════════════
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def build_price(eci: pd.DataFrame, models: pd.DataFrame) -> dict:
    """
    Join the two sources by normalised model name ("Claude Fable 5.2" -> "claudefable52").
    OpenRouter names look like "Anthropic: Claude Fable 5.2", so we drop the prefix.
    We skip variants like "(batch)" and ":free" so each model maps to its standard price.
    """
    m = models.copy()
    m = m[~m["id"].str.contains(":", na=False) & ~m["name"].str.contains(r"\(", na=False)]
    m["key"] = m["name"].str.split(":", n=1).str[-1].map(_norm)
    m["prompt"] = pd.to_numeric(m["prompt"], errors="coerce")
    m["completion"] = pd.to_numeric(m["completion"], errors="coerce")
    # Blended price per 1M tokens, assuming 3 input tokens per output token (industry convention).
    m["price"] = (3 * m["prompt"] + m["completion"]) / 4 * 1e6
    m = m[m["price"] > 0].drop_duplicates("key")

    recent = eci[eci["date"] >= TODAY - pd.DateOffset(months=18)].copy()
    recent["key"] = recent["name"].map(_norm)
    joined = recent.merge(m[["key", "id", "price"]], on="key", how="inner")
    if len(joined) < 20:
        raise sources.SourceError(f"Price join matched only {len(joined)} models; name formats may have changed.")

    # Best-value frontier: walking from cheapest to most expensive, keep a model
    # only if it beats every cheaper model.
    joined = joined.sort_values(["price", "eci"], ascending=[True, False])
    best, frontier = -np.inf, []
    for _, r in joined.iterrows():
        if r["eci"] > best:
            best = r["eci"]
            frontier.append(r["name"])

    leader = joined.loc[joined["eci"].idxmax()]
    close = joined[joined["eci"] >= leader["eci"] - 5].nsmallest(1, "price").iloc[0]
    ratio = leader["price"] / close["price"]
    headline = (f"{close['name']} gets within 5 points of the top model for {ratio:.0f}x less "
                f"(${close['price']:.2f} vs ${leader['price']:.2f} per million tokens).")
    return {
        "headline": headline,
        "matched": int(len(joined)), "candidates": int(len(recent)),
        "rows": [{"name": r["name"], "org": r["org"], "eci": round(r["eci"], 1), "price": round(r["price"], 4),
                  "open": r["access"] == "Open weights", "frontier": r["name"] in frontier, "id": r["id"]}
                 for _, r in joined.iterrows()],
    }


# ═════════════════════════════════════════════════════════════════════════════
# Chart 5: what developers actually use (OpenRouter token share)
# ═════════════════════════════════════════════════════════════════════════════
def build_usage(usage: pd.DataFrame, capability_leader_org: str, top_n: int = 7) -> dict:
    u = usage.copy()
    slug = u["model_permaslug"].str.split("/").str[0]
    u["lab"] = slug.map(lambda s: OPENROUTER_AUTHORS.get(s, ("Everyone else", "Other"))[0])
    u["country"] = slug.map(lambda s: OPENROUTER_AUTHORS.get(s, ("", "Other"))[1])

    totals = u.groupby("lab")["total_tokens"].sum().drop("Everyone else", errors="ignore")
    keep = totals.sort_values(ascending=False).head(top_n).index.tolist()
    u["group"] = u["lab"].where(u["lab"].isin(keep), "Everyone else")

    daily = u.pivot_table(index="date", columns="group", values="share_of_daily_tokens",
                          aggfunc="sum", fill_value=0).sort_index()
    period = u.groupby("group")["total_tokens"].sum()
    period_share = (period / period.sum()).sort_values(ascending=False)
    china_share = u.loc[u["country"] == "China", "total_tokens"].sum() / u["total_tokens"].sum()

    top_lab = period_share.drop("Everyone else", errors="ignore").index[0]
    leader_share = period_share.get(capability_leader_org, 0.0)
    headline = (f"{top_lab} handles {period_share[top_lab]:.0%} of tokens and Chinese labs {china_share:.0%} in total, "
                f"while {capability_leader_org}, which has the most capable model, gets {leader_share:.0%}. "
                f"Developers pay for good enough and cheap.")
    return {
        "headline": headline,
        "order": keep + ["Everyone else"],
        "dates": daily.index.tolist(),
        "series": {g: [round(v, 4) for v in daily[g].tolist()] for g in keep + ["Everyone else"] if g in daily},
        "period_share": {g: round(v, 4) for g, v in period_share.items()},
        "country": {g: (u.loc[u["group"] == g, "country"].mode().iat[0] if g != "Everyone else" else "Other")
                    for g in period_share.index},
        "china_share": round(china_share, 4),
        "window": f"{u['date'].min()} to {u['date'].max()}",
    }


# ═════════════════════════════════════════════════════════════════════════════
# Chart 6: the compute race (Epoch chip sales, H100-equivalents per quarter)
# ═════════════════════════════════════════════════════════════════════════════
def build_chips(chips: pd.DataFrame) -> dict:
    c = chips.copy()
    c["quarter"] = pd.to_datetime(c["Start date"]).dt.to_period("Q").astype(str)
    c["designer"] = c["Chip manufacturer"]
    q = c.pivot_table(index="quarter", columns="designer", aggfunc="sum",
                      values="Compute estimate in H100e (median)", fill_value=0).sort_index()

    # Start when most designers are tracked, stop at the last quarter where nearly
    # all of them have reported (a missing designer would look like a collapse).
    reporting = (q > 0).sum(axis=1)
    full = reporting[reporting >= len(q.columns) - 1].index
    q = q.loc[full.min():full.max()]

    latest = q.iloc[-1]
    share = latest / latest.sum()
    us = sum(v for d, v in share.items() if CHIP_COUNTRY.get(d) == "US")
    china = sum(v for d, v in share.items() if CHIP_COUNTRY.get(d) == "China")
    headline = (f"NVIDIA shipped {share.get('Nvidia', 0):.0%} of new AI compute in {q.index[-1].replace('Q', ' Q')} "
                f"and US designers {us:.0%}. Google's TPUs are the only real challenger at {share.get('Google', 0):.0%}; "
                f"all Chinese chips combined are {china:.0%}.")

    # Four groups instead of six designers: more than ~4 stacked colors stop being
    # readable (and fail the colorblind check). Per-designer detail stays in the table.
    groups = {
        "NVIDIA": ["Nvidia"], "Google TPU": ["Google"],
        "Other US (AMD, Amazon)": ["AMD", "Amazon"], "China (Huawei, Cambricon)": ["Huawei", "Cambricon"],
    }
    series = {g: [int(v) for v in q[[d for d in ds if d in q.columns]].sum(axis=1).tolist()]
              for g, ds in groups.items()}
    return {
        "headline": headline,
        "quarters": q.index.str.replace("Q", " Q").tolist(),
        "order": list(groups),
        "series": series,
        "by_designer": {CHIP_NAMES.get(d, d): [int(v) for v in q[d].tolist()] for d in q.columns},
        "latest_share": {CHIP_NAMES.get(d, d): round(v, 4) for d, v in share.sort_values(ascending=False).items()},
    }


# ═════════════════════════════════════════════════════════════════════════════
def main() -> int:
    failures, meta = [], {"fetched_at": sources.fetched_at(), "sources": {}}

    def step(name, fn):
        try:
            fn()
        except Exception as exc:  # keep going; other charts can still update
            failures.append(f"{name}: {exc}")
            traceback.print_exc()

    state = {}

    def capability():
        df = prep_eci(sources.get_eci())
        state["eci"] = df
        frontier = build_frontier(df)
        state["leader_org"] = frontier["kpis"]["leader_org"]
        write("frontier", frontier)
        write("leaderboard", build_leaderboard(df))
        write("gap", build_gap(df))
        meta["sources"]["eci"] = {"as_of": df["date"].max().strftime("%Y-%m-%d"), "models": len(df)}

    def price():
        if "eci" not in state:
            raise sources.SourceError("skipped because ECI failed")
        write("price", build_price(state["eci"], sources.get_openrouter_models()))

    def usage():
        u = sources.get_openrouter_usage()
        write("usage", build_usage(u, state.get("leader_org", "Anthropic")))
        meta["sources"]["usage"] = {"as_of": str(u["date"].max())}

    def chips():
        c = build_chips(sources.get_chip_sales())
        write("chips", c)
        meta["sources"]["chips"] = {"as_of": c["quarters"][-1]}

    step("capability", capability)
    step("price", price)
    step("usage", usage)
    step("chips", chips)

    meta["failures"] = failures
    write("meta", meta)
    for f in failures:
        print(f"FAILED  {f}", file=sys.stderr)
    print(f"Built {4 - len(failures)}/4 data groups -> {OUT}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
