# The AI Race, honestly measured

**Who's actually winning the AI race? It depends on what you measure.** Capability, price, usage and compute tell four different stories, and they don't agree.

A static data story with six charts, refreshed every day from public data. Every headline on the page is computed from the data, so the sentences change when the numbers do.

## The six charts

| # | Question | Source |
|---|----------|--------|
| 1 | Who holds the state of the art, and since when? | Epoch AI, Epoch Capabilities Index |
| 2 | Is the leader actually ahead, or is it a tie? (confidence intervals) | Epoch AI, ECI |
| 3 | How far behind are open-weight models? | Epoch AI, ECI (lag calculated here) |
| 4 | How much capability do you get per dollar? | Epoch AI ECI × OpenRouter list prices |
| 5 | What do developers actually use? | OpenRouter rankings (token share) |
| 6 | Who builds the chips? | Epoch AI, Data on AI chip sales |

## Why these sources (and not others)

The v1 dashboard used HuggingFace downloads, a scraped SWE-bench page, and hand-picked benchmarks. v2 keeps only sources where **the metric matches the claim**:

- **Epoch Capabilities Index**: one capability score per model, combining many benchmarks, with confidence intervals. Better than picking 5 benchmarks, which saturate and can be cherry-picked.
- **OpenRouter rankings**: real token usage, CC BY 4.0. Caveat shown on the page: it covers OpenRouter traffic (mostly developers), not the whole market.
- **Epoch chip sales**: compute shipped in H100-equivalents, i.e. actual market share, instead of counting chip models.
- **Dropped**: HuggingFace downloads (inflated by re-uploads), SWE-bench scraping (fragile, stale), PyPI and context windows (no story).

## Architecture

```
pipeline/
  sources.py   download each source + check its "contract" (columns, row count, freshness)
  build.py     turn raw data into one small JSON per chart, including its headline
site/
  index.html   the page
  styles.css   design tokens (light + dark, colorblind-checked palette)
  app.js       draws charts with Plotly from site/data/*.json, no calculations
  data/        JSON snapshots, committed daily by the GitHub Action
.github/workflows/refresh.yml   daily: build → commit data → deploy to GitHub Pages
```

**Why static + daily snapshots instead of a live Dash server?**
- No server: no cold starts, nothing to keep awake, free hosting.
- **Fail loudly in the pipeline, never in front of a visitor.** v1 broke for weeks because Epoch renamed one column and the error showed on the live page. Now a broken source fails the GitHub Action (you get an email), its chart keeps yesterday's data, and every other chart still updates.
- The git history of `site/data/` becomes a free daily archive.

## Run locally

```bash
pip install -r pipeline/requirements.txt
python pipeline/build.py          # writes site/data/*.json
cd site && python -m http.server  # open http://localhost:8000
```

## Licenses and attribution

- Epoch AI data: CC BY 4.0. Credit: Epoch AI, epoch.ai.
- OpenRouter rankings data: CC BY 4.0. Source: OpenRouter (openrouter.ai/rankings).
- OpenRouter list prices from the public models API.
