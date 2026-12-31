import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
from scipy.optimize import brentq

st.set_page_config(page_title="DCF Valuation Tool", layout="wide")
st.title("DCF Valuation Tool")
st.write("Five-year free cash flow DCF for US and Bursa companies. "
         "Choose how the base cash flow is set, since it drives most of the result.")

COMPANIES = {
    "Coca-Cola (KO)": "KO",
    "Apple (AAPL)": "AAPL",
    "Nike (NKE)": "NKE",
    "Microsoft (MSFT)": "MSFT",
    "Procter & Gamble (PG)": "PG",
    "Tenaga Nasional (5347.KL)": "5347.KL",
    "Petronas Chemicals (5183.KL)": "5183.KL",
    "Nestle Malaysia (4707.KL)": "4707.KL",
    "Other (type a ticker)": None,
}

# ---------- Sidebar ----------
st.sidebar.header("Company")
choice = st.sidebar.selectbox("Select a company", list(COMPANIES.keys()))
ticker = COMPANIES[choice]
if ticker is None:
    ticker = st.sidebar.text_input("Ticker (e.g. AAPL or 5347.KL)").strip().upper()
    if not ticker:
        st.info("Type a ticker in the sidebar to begin.")
        st.stop()

st.sidebar.header("Assumptions")
growth = st.sidebar.slider("FCF growth, years 1-5 (%)", 0.0, 15.0, 4.0, 0.5) / 100
terminal_growth = st.sidebar.slider("Terminal growth (%)", 0.0, 5.0, 2.5, 0.25) / 100
wacc = st.sidebar.slider("Discount rate / WACC (%)", 4.0, 15.0, 7.5, 0.25) / 100

if wacc <= terminal_growth + 0.005:
    st.error("WACC must be clearly higher than terminal growth.")
    st.stop()

# ---------- Data ----------
@st.cache_data(ttl=3600)
def load(t):
    s = yf.Ticker(t)
    try:
        info = s.info or {}
    except Exception:
        info = {}
    fast = {}
    for k, name in [("shares", "shares"), ("price", "last_price"), ("currency", "currency")]:
        try:
            fast[k] = s.fast_info[name]
        except Exception:
            pass
    cf = s.cashflow
    bs = s.balance_sheet
    if cf is None or cf.empty or bs is None or bs.empty:
        raise ValueError("no financial statements returned")
    return info, fast, cf, bs

def row(df, names):
    for n in names:
        if n in df.index:
            return df.loc[n]
    return None

try:
    info, fast, cf, bs = load(ticker)
    fcf = row(cf, ["Free Cash Flow"]).dropna().sort_index()
    debt = row(bs, ["Total Debt"]).iloc[0]
    cash = row(bs, ["Cash Cash Equivalents And Short Term Investments",
                    "Cash And Cash Equivalents"]).iloc[0]

    shares = info.get("sharesOutstanding") or fast.get("shares")
    if not shares:
        r = row(bs, ["Ordinary Shares Number", "Share Issued"])
        shares = r.iloc[0] if r is not None else None
    if not shares:
        raise ValueError("shares outstanding not available")

    price = (info.get("currentPrice") or info.get("regularMarketPrice")
             or fast.get("price"))
except Exception as e:
    st.error(f"Could not load data for {ticker}: {type(e).__name__}: {e}")
    st.stop()

ocf = row(cf, ["Operating Cash Flow"])
capex = row(cf, ["Capital Expenditure"])
wc = row(cf, ["Change In Working Capital"])
norm = None
if ocf is not None and capex is not None and wc is not None:
    norm = (ocf - wc + capex).dropna().sort_index()

currency = info.get("currency") or fast.get("currency")
fin_currency = info.get("financialCurrency")
if currency and fin_currency and currency != fin_currency:
    st.warning(f"Price is in {currency} but financials are in {fin_currency}. "
               "The value per share is NOT comparable to the price without conversion.")

# ---------- Base cash flow choice ----------
methods = {
    "Raw FCF: average": fcf.mean(),
    "Raw FCF: median": fcf.median(),
    "Raw FCF: latest year": fcf.iloc[-1],
}
if norm is not None:
    methods["Normalised FCF: average"] = norm.mean()
    methods["Normalised FCF: median"] = norm.median()
methods["Manual (millions)"] = None

method = st.sidebar.radio("Base free cash flow", list(methods.keys()))
if methods[method] is None:
    base = st.sidebar.number_input("Base FCF (millions)", value=1000.0, step=100.0) * 1e6
else:
    base = methods[method]

# ---------- DCF ----------
def dcf(base, g, tg, w):
    yrs = np.arange(1, 6)
    proj = base * (1 + g) ** yrs
    disc = (1 + w) ** yrs
    tv = proj[-1] * (1 + tg) / (w - tg)
    ev = (proj / disc).sum() + tv / disc[-1]
    return (ev - debt + cash) / shares, ev, tv / disc[-1] / ev

value, ev, tv_share = dcf(base, growth, terminal_growth, wacc)

st.subheader(f"{info.get('longName', ticker)} ({ticker})")
if base <= 0:
    st.warning("Base free cash flow is zero or negative, so the DCF is not meaningful. "
               "Choose a different base method.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("DCF value per share", f"{value:,.2f}")
c2.metric("Current price", f"{price:,.2f}" if price else "n/a")
c3.metric("Upside / downside", f"{(value / price - 1) * 100:,.1f}%" if price else "n/a")
c4.metric("Terminal value share of EV", f"{tv_share * 100:.0f}%")

try:
    implied = brentq(lambda w: dcf(base, growth, terminal_growth, w)[0] - price,
                     terminal_growth + 0.001, 0.30)
    st.caption(f"Implied WACC at the current price: {implied * 100:.2f}% "
               f"(your assumption: {wacc * 100:.2f}%)")
except Exception:
    st.caption("Implied WACC could not be solved for these inputs.")

# ---------- Cash flow history ----------
st.subheader("Free cash flow history (millions)")
hist = pd.DataFrame({"Raw FCF": fcf / 1e6})
if norm is not None:
    hist["Normalised FCF (excl. working capital)"] = norm / 1e6
hist.index = [d.year for d in hist.index]
st.bar_chart(hist)

# ---------- Sensitivity ----------
st.subheader("Sensitivity: value per share")
waccs = [wacc + d for d in (-0.02, -0.01, 0, 0.01, 0.02)]
tgs = [terminal_growth + d for d in (-0.01, -0.005, 0, 0.005, 0.01)]
table = pd.DataFrame(
    {f"g={tg:.1%}": [dcf(base, growth, tg, w)[0] if w > tg + 0.002 else np.nan
                     for w in waccs] for tg in tgs},
    index=[f"WACC {w:.2%}" for w in waccs],
)
st.dataframe(table.style.format("{:.2f}"))

with st.expander("Methodology and limitations"):
    st.markdown("""
**Method:** Five years of free cash flow are projected from a base figure at the chosen growth rate,
discounted at the WACC, plus a terminal value (growing perpetuity). Enterprise value minus total debt
plus cash gives equity value, divided by shares outstanding.

**Normalised FCF:** operating cash flow minus the change in working capital, minus capital expenditure.
It strips out working capital swings that can distort a single year.

**Implied WACC:** the discount rate at which the DCF value equals the current market price.

**Limitations:**
- Terminal value is usually 70-80% of enterprise value, so results are very sensitive to WACC and terminal growth.
- The base cash flow choice can change the answer drastically. Check the annual report for one-off items.
- Not suitable for banks and insurers, and a poor fit for regulated utilities.
- Data comes from Yahoo Finance and may contain errors.
""")