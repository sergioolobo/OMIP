# OMIP Futures Price Forecasting System

Production-quality forecasting system for **OMIP forward contracts** on the Iberian electricity market (MIBEL). Predicts settlement / mark-to-market prices for quarterly and annual contracts (Q3/26, Q4/26, Q1/27, Q2/27, YR27, YR28).

## Dashboard Trading (main tab)

The Streamlit app (`scripts/07_dashboard.py`) opens on **Dashboard Trading**, followed by **Dashboard Pricing**, **Compra** and **OMIP**.
The two forecast tabs are switched off for now, to free memory: the OMIP forecast since 22/12/2026 (`SHOW_OMIP_TAB` in
`scripts/07_dashboard.py`; the pipeline below still runs every day and feeds the OMIP quotes of the Pricing simulator)
and OMIE day-ahead since 15/12/2026 (`SHOW_OMIE_TAB`; its models and data are no longer deployed). The trading tab
shows, for any period:

| Sub-tab | What it answers |
|---------|-----------------|
| Resumo | Bought vs. consumed, net and absolute imbalance, cost of imbalances, regulation charges, CGS and total energy cost per MWh — each against the previous period — plus conclusions written from the data |
| Compras | *Dia a dia*: one line per day (purchase, consumption, imbalance, prices, costs), a 15-minute view of any day and the offers that did not match. Then, for any chosen purchase — *Conclusões*: how the verified consumption of the reference day becomes the purchase, what to confirm before buying and, afterwards, who caused the imbalance; *Clientes e CPEs*: who consumes less and who consumes more, per customer or per CPE, with filters; *Um cliente*: one customer over time and its hourly curve |
| Desvios | Excess and deficit, what each side cost, bias by hour and weekday, day × hour heat map |
| Preços | OMIE day-ahead price, imbalance prices and spreads, hourly profile, the price we actually paid |
| CGS | Imbalances + regulation charges per MWh consumed, against a reference value, by day/week/month |
| Mercado | Imbalance cost per MWh of every market agent (public REN data) and where NOSSA Energia ranks |
| Carteira | The electricity portfolio from day X to day Y (its own dates): GWh/year and supply points at the start and at the end, who joined, who left and why, by agent, voltage level, municipality, customer or CPE, and what is already scheduled |
| Dados | Coverage of each source and the warnings raised while reading it |

Code: `scripts/trading_tab.py` (UI) and `scripts/trading_dados.py` (loading + maths, no Streamlit).
Test: `python scripts/teste_trading.py` (hand-made numbers; must print `0 falha(s)`).

The three per-purchase sub-tabs of **Compras** have their own files: `scripts/compras_clientes.py` (UI), `scripts/clientes_dados.py`
(loading + maths) and `scripts/teste_clientes.py` (test). Its data comes from `clientes_dados.py` in the «Compra OMIE» project, from the load curves
the daily purchase already downloaded: `clientes/dados/` is plain and git-ignored, `clientes/pub/` is encrypted like
`trading/pub/`. Customer tax numbers, bank accounts, e-mails and phone numbers are never included. With neither folder
those sub-tabs say there is no data yet and everything else works as usual.

**Carteira** works the same way: `scripts/carteira_tab.py` (UI), `scripts/carteira_dados.py` (loading + maths) and
`scripts/teste_carteira.py` (test, including the screen). Every change is one movement — `E` joined, `S` left, `R` annual
consumption revised — so start + joined − left + revisions always equals the end. `carteira_dados.py` in the «Compra OMIE»
project writes `carteira/dados/` (plain, git-ignored) and `carteira/pub/` (encrypted) from the EGASI database, read-only.

### Where the data comes from

The data is **not** produced by this repo's pipeline. It is generated on the company PC by
`trading_dados.py` in the «Compra OMIE» project, from the REN settlement documents pasted into the
«Cálculo do CGS» workbooks (final position, verified quantity, prices, charges — per quarter-hour since
30/12/2024), the day-ahead offers sent to OMIE, and public OMIE/REN data:

```bash
python trading_dados.py               # writes trading/dados/*.csv (plain; git-ignored; local use)
python trading_dados.py --cifrar      # also writes trading/pub/*.bin (encrypted, one file per month)
python trading_dados.py --publicar    # encrypts, then commits and pushes trading/pub only
```

**This repository is public and so is the server**, so company data only ever reaches git encrypted
(`trading/pub/`, Fernet with a key derived from a password by PBKDF2-HMAC-SHA256). The dashboard asks
for that password before showing the trading tab. `trading/dados/` (plain
CSV) is git-ignored and exists only on the PC that generates it — when it is present the dashboard
reads it and asks for nothing. The password is typed in a terminal (`--palavra-passe`), never passed
as an argument, and is stored on that PC with Windows DPAPI.

## Dashboard Pricing (second tab)

Tariffs, prices and customers of the portfolio, and a tariff simulator to build special tariffs for strategic
customers. Same team password as the trading tab (entering it in either tab opens both).

| Sub-tab | What it answers |
|---------|-----------------|
| Resumo | CPEs, customers, annual consumption, tariffs in use, average prices of fixed tariffs with and without network tariffs, average agent K, indexed share, MAX/FLEX/indexed split per voltage level, conclusions |
| Tarifários | Most used tariffs (by consumption or by number of CPEs), every tariff and family with average / lowest / highest price and average K |
| Preços | Price distribution per voltage level and time-of-use option, price vs. consumption, the 15 most expensive and cheapest CPEs, agent K, indexed tariffs with an estimated equivalent price, capacity prices |
| Clientes | Searchable customer table, consumption concentration, one customer's CPEs, contracts ending in 30–365 days, CPEs switching supplier, special prices |
| Agentes | Consumption, average price, average K and indexed share per sales agent |
| Simulador | A personalised offer: today's OMIP quotes (months, quarters, years — `scripts/data/raw/omip_futures_historical.csv`) reconciled so every quoted quarter and year averages to its quote, spread over each quarter-hour of the contract by the historical OMIE shape (month × weekday/Saturday/Sunday), the customer's load curve (from the daily curves of the purchase process, an uploaded EGASI/OLMC export, or an ERSE profile) and the time-of-use periods in force on each day (the current ERSE ones, and those of Directive 3/2026 from April 2027). On top, editable assumptions — margin on OMIE (×1.1), CGS, indirect costs, internal K, agent K, losses, network tariffs — with the **MAX** calculation (OMIE × margin + costs + K) or the **FLEX** one ((OMIE × margin + CGS + costs + K) × losses + TAR); prices for the four payment options, annual bill and margin, comparison with the current tariff, the competition and the portfolio; Excel export and JSON templates |
| Dados | Sources, warnings, default assumptions, period weights and profile-weighted OMIE |

Code: `scripts/pricing_tab.py` (UI) and `scripts/pricing_dados.py` (loading + maths, no Streamlit).
Test: `python scripts/teste_pricing.py` (hand-made numbers; must print `0 falha(s)`).
Data: generated by `pricing_dados.py` in the «Compra OMIE» project from the EGASI «Lista de Preços» and the daily
«Lista de Pontos de Entrega»; `pricing/dados/` is plain and git-ignored, `pricing/pub/` is encrypted like
`trading/pub/`. Customer tax numbers, bank accounts, e-mails and phone numbers are never included.

## Compra (third tab)

Runs the daily OMIE purchase from the dashboard. **Nothing runs on this server**: the tab only frames a page served by a
program (`central.py`, in the private «Compra OMIE» project) on the company PC, at `http://127.0.0.1:8785/`, which the
visitor's own browser fetches from that same PC. On any other computer the frame stays empty. No purchase data passes through
or is stored here.

- The frame only loads after a click (`?compra=1` keeps it open), because Chrome and Edge ask once whether this site may
  access the computer (Local Network Access). Without that permission the frame is blocked.
- The local program asks once to authorise the address of this dashboard, and only answers to the PC it runs on.
- The port is fixed on both sides: `ENDERECO` in `scripts/compra_tab.py` and `CENTRAL_PORTA` in the other project.
- Browsers ignore `confirm()`/`alert()` in a cross-origin frame: the framed pages must use `<dialog>`.

Code: `scripts/compra_tab.py`. Test: `python scripts/teste_compra.py` (must print `0 falha(s)`).

## OMIP (fourth tab)

The electricity futures of Portugal and Spain (base load, and solar for Spain; monthly, quarterly and yearly contracts): what each delivery period costs
today, how those prices moved, and whether the market got it right. Same team password as the other tabs. Not to be confused with *Previsão OMIP*, the price
forecast below, which is switched off.

| Section | What it answers |
|---------|-----------------|
| Four figures | The next month, quarter and year in Portugal and the 12-month index, each with its last 30 sessions |
| Curva forward | Every day of the next 12 months at the price of the shortest contract that covers it (month, quarter, year), or one point per contract of one type; Portugal and Spain, and against the session of a week, a month or three months ago |
| Evolução | How the 12-month index or up to six contracts moved, open or already delivered, since 2018 |
| Expectativa e realizado | For every month, quarter and year already closed: the last quote before delivery, the average quote and the actual OMIE average in Portugal, with the errors |
| Todos os contratos | Settlement price, change on the previous session, 12-month average / minimum / maximum and trend of every Spanish contract: solar on the left, base load on the right |
| Perceber os futuros | What each thing means and where it comes from |

Colours have one meaning in the whole tab: green is cheaper and red is dearer for whoever buys energy. In the expectation table, green means the
future was below what OMIE turned out to be; the bigger the error, the stronger the colour (full strength at 50 %).

Code: `scripts/omip_tab.py` (UI), `scripts/omip_dados.py` (maths, no Streamlit). Test: `python scripts/teste_omip.py` (made-up
bulletins and hand-made numbers, including the screen; must print `0 falhas`).

**Data.** `scripts/omip_publico.py` reads the settlement prices from OMIP's daily market bulletins (PDF) and the day-ahead prices
from OMIE's public files, and writes `omip/pub/` (one encrypted file per year of sessions, plus the base). It runs on a company
server, not on a PC, every day at 19:00 Lisbon time and every half hour until 22:30 if the bulletin is late (about 9 in 10 are out by 19:00;
the latest in 2026 came out at 20:26): `scripts/servidor_publico/omip.sh`, `omip-publico.service` and `.timer`, installed by
`instalar.sh` next to the 10:00 job. A run with nothing new publishes nothing. The bulletins are public, but OMIP's legal notice does not allow
republishing them, and this repository is public: that is why the data is encrypted.

- Prices are read from the last two columns with decimals, and each quote must equal the previous session's plus the change
  printed in the bulletin. A bulletin that fails that check, repeats the previous day's prices (OMIP did that a few times until
  2021) or cannot be read is left out, with a message, and tried again on every run for 45 days; the other sessions are kept.
- The solar futures (FTS, Spain only) are read and checked on their own: if they fail, the session is kept without them, with a warning.
- The tab warns when the last session is more than five days old.
- On the server: `systemctl list-timers omip-publico.timer`, `journalctl -u omip-publico.service -n 20`.

## Dark and light mode

The dashboard opens **dark**. The button in the header switches to light and back, without reloading (nobody loses the password or the filters), and
the browser remembers the choice. The choice belongs to each viewer, never to the server.

Code: `scripts/tema.py`. Every colour is a pair (light, dark): `tema.Cores` and `tema.Escala` give the one of whoever is looking, so palettes are
never copied to module-level variables nor used inside cached functions. The page itself uses CSS variables (`--n-…`), which flip at once; the charts are
drawn by the server and follow. Streamlit's own widgets take their colours from `[theme.light]` and `[theme.dark]` in `.streamlit/config.toml`, and the
button switches them through Streamlit's own menu; if a new version changes that menu, the button saves the choice and reloads the page instead.
Test: `python scripts/teste_tema.py` (contrast, no loose colours in the tabs, two viewers with different themes, the whole dashboard in both; must
print `0 falha(s)`).

## Use Cases

1. **Price level forecasting** — What will Q4/26 settle at in 30/60/90 days?
2. **Directional signal** — Should I close my position now or wait?

## Architecture

Two-layer ensemble per contract:

| Layer | Model | Role |
|-------|-------|------|
| 1 | Ridge Regression (scaled) | Captures fundamental linear relationships |
| 2 | XGBoost on Ridge residuals | Captures non-linear patterns and interactions |
| 3 | Weighted average | Quarterly: 40% Ridge + 60% XGB · Annual: 65% Ridge + 35% XGB |

Quantile XGBoost models provide 80% prediction intervals.

## Setup

```bash
# 1. Clone / navigate to the project
cd OMIPForecast

# 2. Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create a .env file with API keys
echo "ENTSOE_API_KEY=your_key_here" > .env
echo "ESIOS_API_KEY=your_key_here" >> .env
```

### Environment Variables

| Variable | Required For | How to Obtain |
|----------|-------------|---------------|
| `ENTSOE_API_KEY` | Wind/solar generation, demand data | Register at [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) |
| `ESIOS_API_KEY` | Spanish hydro reservoir levels | Request from [REE/ESIOS](https://api.esios.ree.es/) |

## Running the Pipeline

Execute each script **in order** from the project root:

```bash
# Step 1 — Download all raw data
python scripts/01_collect_data.py

# Step 2 — Build feature dataset
python scripts/02_build_features.py

# Step 3 — Cointegration & stationarity diagnostics
python scripts/03_cointegration_check.py

# Step 4 — Train models (walk-forward validation)
python scripts/04_train_models.py

# Step 5 — Generate evaluation charts and metrics
python scripts/05_evaluate_models.py

# Step 6 — Generate forward-looking forecasts
python scripts/06_forecast.py

# Step 7 — Launch the interactive dashboard
streamlit run scripts/07_dashboard.py
```

The pipeline is **resumable** — each step saves intermediate outputs so you can re-run from any point.

## Manual Data Sources

Some data sources require manual CSV/Excel placement:

| File | Location | Notes |
|------|----------|-------|
| OMIP settlement prices | `data/raw/omip_manual.xlsx` | Download from [omip.pt](https://www.omip.pt/en/dados-mercado), or use `commodity_data` library (see below). Columns: `date`, `contract_name`, `settlement_price`, `volume` |
| PT production breakdown | `data/raw/Production Breakdown PT.xlsx` | Download from [REN Data Hub](https://datahub.ren.pt/). 15-min resolution. Provides wind, solar, hydro generation, and demand for Portugal. |
| German power futures | `data/raw/German Power Futures Historical Data.csv` | Download from [investing.com](https://www.investing.com/commodities/german-power-baseload-futures-historical-data). Investing.com CSV format. |
| Spanish hydro reservoirs | `data/raw/hydro_reservoirs.csv` | Auto-appended weekly from [embalses.net](https://www.embalses.net/). For full backfill, place a manual CSV with columns: `date`, `hydro_es` (hm³). |

### OMIP data via commodity_data (optional)

The [`commodity_data`](https://github.com/Oneirag/commodity_data) library can automate OMIP settlement price downloads. It requires a running `ong_tsdb` database:

```bash
# 1. Install from GitHub
pip install git+https://github.com/Oneirag/ong_tsdb.git
pip install git+https://github.com/Oneirag/commodity_data.git

# 2. Create config file at ~/.config/ongpi/commodity_data.yml
# 3. Start the ong_tsdb server
# 4. Run 01_collect_data.py — it will use OmipDownloader automatically
```

If `commodity_data` is not installed, the pipeline falls back to `omip_manual.xlsx`.

## Configuration

All parameters are centralised in `config.py`:

- **CONTRACTS** — list of active OMIP contract identifiers
- **XGBOOST_PARAMS** — hyperparameters for the XGBoost layer
- **ENSEMBLE_WEIGHTS** — Ridge vs XGB blend per horizon
- **WF_N_SPLITS / WF_GAP_WEEKS** — walk-forward validation settings
- **STORM_ANOMALY_START/END** — anomaly exclusion period (down-weighted, not removed)
- **SIGNAL_THRESHOLD_PCT** — directional signal threshold (default 3%)
- **CACHE_FRESHNESS_DAYS** — skip re-downloads if files are newer than this

## Project Structure

```
OMIPForecast/
├── config.py                   # Central configuration
├── requirements.txt
├── data/
│   ├── raw/                    # Downloaded raw files
│   └── processed/              # Cleaned master dataset
├── models/                     # Saved .pkl model files
├── outputs/
│   ├── forecasts/              # Forecast CSVs
│   └── charts/                 # PNG charts
├── scripts/
│   ├── 01_collect_data.py
│   ├── 02_build_features.py
│   ├── 03_cointegration_check.py
│   ├── 04_train_models.py
│   ├── 05_evaluate_models.py
│   ├── 06_forecast.py
│   └── 07_dashboard.py
└── logs/
    └── pipeline.log
```

## Key Drivers Modelled

- **Fuel costs**: TTF natural gas, API2 coal, EUA CO2 allowances
- **Hydro**: Spanish reservoir anomaly (embalses.net)
- **Renewables**: Wind + solar penetration ratio (PT: REN Data Hub, ES: ENTSO-E)
- **Demand**: Weekly Iberian electricity load (PT: REN Data Hub, ES: ENTSO-E)
- **Anchors**: German EEX Cal/Quarter futures, EUR/USD FX
- **Technical**: Autoregressive lags, momentum, volatility, curve slope, risk premium
