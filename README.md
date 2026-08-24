# DataOps Workbench

A Streamlit workbench that takes a messy business spreadsheet and shows its work:
profiling it, cleaning it onto a declared schema, validating it against explicit
rules, analysing what survived, reconciling it against a previous snapshot, and
exporting the whole audit trail.

Built as a portfolio demonstration of a data-quality pipeline. Everything it runs
on is synthetic or public sample data.

---

## What it demonstrates

| Capability | Where it lives |
|---|---|
| CSV / XLSX / public-API ingestion with explicit failure modes | `dataops/ingestion.py` |
| Deterministic normalisation onto a canonical schema | `dataops/normalization.py` |
| Dataset and column profiling, before and after cleaning | `dataops/profiling.py` |
| Declarative data-quality rules producing a row-level issue ledger | `dataops/validation.py` |
| Derived revenue metrics, KPIs and chart-ready aggregates | `dataops/analytics.py` |
| Key-based reconciliation between two snapshots | `dataops/reconciliation.py` |
| CSV / JSON / Markdown / ZIP export artefacts | `dataops/reporting.py` |
| The one place the stages are wired together | `dataops/pipeline.py` |

The Streamlit layer (`app.py`, `dataops/ui/`, `dataops/charts.py`) only renders
objects the core already produced. No business rule, threshold or derived number
is defined in the UI, which is what makes the logic testable without a browser.

## Quick start

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
streamlit run app.py
```

Then pick **Messy orders (CSV)** in the sidebar — the bundled sample carries every
defect class the tool is built to find.

To run the tests as well:

```bash
pip install -e ".[dev]"
pytest -m "not integration"
```

## What the pipeline actually does

**Ingest.** CSV encoding and delimiter are detected rather than assumed; ragged
rows are skipped and reported instead of raising. Excel keeps its native types.
The public API ([Fake Store API](https://fakestoreapi.com) — no key, no account)
falls back to a committed snapshot if it is unreachable, so a third-party outage
never breaks the page.

**Normalise.** Headers are folded onto the canonical schema through an alias table
(`Order ID`, `order_no`, `orderId` → `order_id`). Whitespace is collapsed; the
usual null spellings (`N/A`, `-`, `NULL`, `nan`) become real nulls. Numbers shed
currency symbols, thousands separators and accountancy negatives. Dates are tried
against a **fixed** format precedence, so `03/04/2024` resolves the same way on
every machine and every run. Excel serial numbers are recognised.

Two rules make the output trustworthy:

- **Nothing is invented.** A value that cannot be converted becomes null *and*
  gains a row in the coercion ledger, so it stays visible downstream.
- **Nothing is silently dropped.** Only entirely blank rows are removed, and the
  count is reported.

**Validate.** Ten rule families — schema completeness, required fields, unique
business key, date and numeric parseability, positivity, ranges, controlled
vocabularies, and IQR outlier detection — produce one **issue ledger**: a row per
`(record, column, problem)`. Every number the app shows is a view over that single
table, so the pass rate, the issue counts and the rejected-records export can
never disagree.

Failing records are never deleted. They are separated and exported with a
`dq_issues` column naming what to fix. Outliers are warnings, so they flag a row
without rejecting it.

Issues come at two levels. Most are row-level. A required canonical column being
absent is a *dataset-level* error, and it blocks every record — no row can be
checked against a schema that is missing a required field, so the pass rate is 0
and no business metric is quoted. Missing **optional** columns stay warnings and
never block, which is why the public API source validates cleanly despite
supplying no region, channel or status.

**Analyse.** Revenue metrics are derived on the *passing* subset only, and the UI
always states the row count a number is based on. Reporting revenue that included
rejected rows would defeat the point of the tool.

**Reconcile.** Two snapshots are diffed on a business key into four buckets — only
in current, only in comparison, changed, unchanged — plus a field-level diff.
Both sides go through identical cleaning first, so formatting differences never
register as business changes. Numbers compare with a relative tolerance, dates at
day granularity, and two nulls count as equal.

**Export.** Up to 14 artefacts: the cleaned dataset, the passing and rejected
splits, the issue ledger, the column profile, the conversion failures, the
reconciliation buckets, and the quality report as both JSON and Markdown. Given
identical inputs and a fixed generation timestamp, every export artefact and the
ZIP are byte-for-byte reproducible. An interactive download stamps the time it
was produced, so repeating it later intentionally yields a different
generated-at value.

## Sample data

All synthetic — no real customer, employer or personal data anywhere. The fixed
seed makes the generated **data content** deterministic: the same records, order
and values on every run. Raw file bytes are not guaranteed to match across
platforms, since CSV line endings differ between Windows and POSIX and an `.xlsx`
is a zip carrying its own creation timestamp — so compare regenerated samples by
parsed content rather than by file hash.

```bash
python scripts/generate_sample_data.py     # regenerate the three sample files
python scripts/refresh_api_fixture.py      # refresh the offline API snapshot
```

`data/sample_orders_messy.csv` is 317 source rows — 300 clean base records plus
8 exact duplicates, 6 rows reusing an existing `order_id` with different values,
and 3 blank rows — under untidy human-written headers, with five date formats,
four price formats, missing values spelled six ways, unparseable values,
impossible values, labels outside the vocabulary, and statistical outliers.
`data/sample_orders_messy.xlsx` is the same records as exported by "a different
system" — camelCase headers, native Excel types, a stray blank column — which is
why the two produce identical validated results.
`data/sample_orders_prior_snapshot.csv` is "last month's export" (298 rows) for
the reconciliation demo.

## Tests

```bash
pytest -m "not integration"        # the default suite, no network
pytest                             # adds one test that calls the live API
pytest --cov=dataops --cov-report=term-missing
```

367 non-integration tests, 97% statement coverage of `dataops/` (the UI and chart
modules are excluded from the coverage target — they render objects the core
tests already assert on).

The suite leans on two kinds of input: small hand-built frames where the expected
answer can be stated exactly, and the committed samples where the assertions are
invariants rather than magic numbers — no row is lost or invented, the splits
partition the input, the CSV and XLSX of the same data agree, a dataset reconciled
against itself finds nothing, and every stage is deterministic across runs.

`tests/test_app_smoke.py` covers the one seam unit tests cannot reach: it drives
`app.py` through Streamlit's `AppTest` harness and asserts the page renders with
no uncaught exception across every data source and control. It asserts almost
nothing about content — that is the core's job — but it is what catches a widget
call that is invalid for the installed Streamlit version, which is a failure mode
that leaves the module importable and the server serving while the app is broken
on every path.

## Layout

```
app.py                     Streamlit entry point — thin, wires sidebar to pipeline
dataops/
  schema.py                canonical column contract, aliases, vocabularies
  ingestion.py             CSV / XLSX / public-API loading
  normalization.py         header, whitespace, null and type canonicalisation
  profiling.py             dataset and column summaries
  validation.py            declarative rule engine → issue ledger
  analytics.py             derived columns, KPIs, chart-ready frames
  reconciliation.py        key-based snapshot diff
  reporting.py             CSV / JSON / Markdown / ZIP artefacts
  pipeline.py              the single tested entry point
  charts.py                Plotly figures (presentation only)
  ui/                      Streamlit rendering: state, components, sections
data/                      synthetic samples + committed API snapshot
scripts/                   deterministic sample and fixture generators
tests/                     pytest suite (one module per core module,
                           plus an app-renders smoke test)
```

## Deployment

Deploys to [Streamlit Community Cloud](https://streamlit.io/cloud) as-is: point it
at this repository with `app.py` as the entry point. `requirements.txt` holds the
runtime dependencies; `.streamlit/config.toml` sets the theme and a 50 MB upload
cap. No secrets, no environment variables, no external services to configure.

## Scope and limitations

This is a portfolio demonstration, not a production system, and should not be
pointed at real customer data. Specifically:

- **No authentication or authorisation.** Anyone who can reach the page can use it.
- **No persistence.** Uploads are processed in memory and are gone on refresh;
  nothing is written to disk or to a database.
- **Single-machine, single-user scale.** Everything runs in pandas in one process.
  It is sized for the kind of file that arrives as an email attachment, not for
  millions of rows.
- **One domain.** The canonical schema, vocabularies and derived metrics are
  written for order lines. Another domain means editing `schema.py`.
- **The rules are a starting point.** Thresholds like the IQR multiplier are
  defaults exposed in the sidebar, not calibrated standards.
- The public API dependency is a third-party demo service; the committed snapshot
  exists precisely because it cannot be relied on.

## Licence

MIT — see [LICENSE](LICENSE).
