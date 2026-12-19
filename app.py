"""GCD of Peak Intervals: iterative vs recursive Euclidean algorithm (Streamlit app).

Finds peaks in a daily weather variable, takes the GCD of the gaps between peaks with two
implementations of Euclid's algorithm, and compares their running time.
"""
import io
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sample_data import BENCH, PEAKS

st.set_page_config(page_title="GCD of Peak Intervals", page_icon="📈", layout="wide")
BUNDLED = "weatherHistory.csv"          # optional: put this file next to app.py


# =====================================================================
#  THE TWO EUCLIDEAN ALGORITHMS
# =====================================================================
def gcd_iterative(a, b):
    while b != 0:
        r = a % b
        a = b
        b = r
    return a


def gcd_recursive(a, b):
    if b == 0:                          # base case
        return a
    return gcd_recursive(b, a % b)      # recursive case


def count_steps(a, b):
    steps = 0
    while b != 0:
        a, b = b, a % b
        steps += 1
    return steps


def trace(a, b):
    rows = []
    while b != 0:
        rows.append({"a": a, "b": b, "a mod b": a % b})
        a, b = b, a % b
    return pd.DataFrame(rows)


def fold_gcd(values, fn):
    g = values[0]
    for x in values[1:]:
        g = fn(g, x)
    return g


def dominant_period(intervals):
    """Largest g >= 2 that divides at least half of the intervals (0 = none)."""
    for g in range(max(intervals), 1, -1):
        c = sum(1 for x in intervals if x % g == 0)
        if c * 2 >= len(intervals):
            return g, c
    return 0, 0


# =====================================================================
#  DATA: CSV -> daily series -> peaks
# =====================================================================
@st.cache_data(show_spinner="Reading CSV...")
def read_csv_bytes(data: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data))


def daily_series(df, date_col, value_col, agg):
    text = df[date_col].astype(str).str[:10]
    dates = pd.to_datetime(text, errors="coerce")
    if dates.isna().mean() > 0.5:                       # maybe DD/MM/YYYY
        dates = pd.to_datetime(text, errors="coerce", dayfirst=True)
    values = pd.to_numeric(df[value_col], errors="coerce")
    t = pd.DataFrame({"date": dates, "v": values}).dropna()
    g = t.groupby("date")["v"]
    return {"Maximum": g.max(), "Average": g.mean(), "Sum": g.sum()}[agg].sort_index()


def find_peaks(series, window, percent):
    """A day is a peak if it is the highest within +-window days and >= the percentile."""
    days = (series.index - pd.Timestamp("1970-01-01")).days.to_numpy()
    vals = series.to_numpy()
    n = len(vals)
    thr = float(np.sort(vals)[min(n - 1, int(percent / 100 * n))])
    peaks = []
    for i in range(n):
        if vals[i] < thr:
            continue
        ok = True
        k = i - 1
        while k >= 0 and days[i] - days[k] <= window and ok:
            if vals[k] >= vals[i]:          # tie: keep the first one
                ok = False
            k -= 1
        k = i + 1
        while k < n and days[k] - days[i] <= window and ok:
            if vals[k] > vals[i]:
                ok = False
            k += 1
        if ok:
            peaks.append(i)
    return thr, peaks


def peaks_table(dates, values):
    df = pd.DataFrame({"Date": pd.to_datetime(dates), "Value": values})
    df["Days since previous peak"] = df["Date"].diff().dt.days
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
    df.insert(0, "No.", range(1, len(df) + 1))
    return df


# =====================================================================
#  BENCHMARK (Python version)
# =====================================================================
def rand_digits(d, rng):
    return rng.randint(10 ** (d - 1), 10 ** d - 1)


@st.cache_data(show_spinner=False)
def bench_python():
    rng = random.Random(42)
    rows = []
    for n in (1000, 10000, 100000):                                   # A
        arr = [12 * rand_digits(5, rng) for _ in range(n)]
        rep = max(1, 300000 // n)
        t0 = time.perf_counter()
        for _ in range(rep):
            gi = fold_gcd(arr, gcd_iterative)
        t1 = time.perf_counter()
        for _ in range(rep):
            gr = fold_gcd(arr, gcd_recursive)
        t2 = time.perf_counter()
        calls = rep * (n - 1)
        rows.append(("A_intervals", n, (t1 - t0) / calls * 1e9, (t2 - t1) / calls * 1e9, 0.0, gi == gr))
    N = 20000
    for d in range(1, 19):                                            # B
        A = [rand_digits(d, rng) for _ in range(N)]
        B = [rand_digits(d, rng) for _ in range(N)]
        t0 = time.perf_counter()
        s1 = sum(gcd_iterative(a, b) for a, b in zip(A, B))
        t1 = time.perf_counter()
        s2 = sum(gcd_recursive(a, b) for a, b in zip(A, B))
        t2 = time.perf_counter()
        steps = sum(count_steps(a, b) for a, b in zip(A, B)) / N
        rows.append(("B_magnitude", d, (t1 - t0) / N * 1e9, (t2 - t1) / N * 1e9, steps, s1 == s2))
    fib = [0, 1]
    while len(fib) < 92:
        fib.append(fib[-1] + fib[-2])
    R = 20000
    for k in range(5, 91, 5):                                         # C
        a, b = fib[k + 1], fib[k]
        t0 = time.perf_counter()
        for _ in range(R):
            x = gcd_iterative(a, b)
        t1 = time.perf_counter()
        for _ in range(R):
            y = gcd_recursive(a, b)
        t2 = time.perf_counter()
        rows.append(("C_fibonacci", k, (t1 - t0) / R * 1e9, (t2 - t1) / R * 1e9, float(count_steps(a, b)), x == y))
    return pd.DataFrame(rows, columns=["experiment", "param", "iter_ns", "rec_ns", "avg_steps", "match"])


def bench_chart(df, title, xlabel, logx=False):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(df["param"], df["iter_ns"], "o-", label="Iterative", color="#2a7ae4")
    ax.plot(df["param"], df["rec_ns"], "s--", label="Recursive", color="#e8833a")
    if logx:
        ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("time per GCD call (ns)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)



# =====================================================================
#  SIDEBAR: data source and settings
# =====================================================================
st.title("Finding Weather Cycles with the GCD of Peak Intervals")
st.caption("Iterative vs recursive Euclidean algorithm. Peaks in daily weather data are found, the gaps between "
           "peaks are measured in days, and the GCD of the gaps is computed with both algorithms.")

sources = []
if os.path.exists(BUNDLED):
    sources.append("Bundled dataset (weatherHistory.csv)")
sources += ["Upload a CSV file", "Result of the C++ program (no file needed)"]

with st.sidebar:
    st.header("Data")
    source = st.radio("Data source", sources)
    series = None
    if source != sources[-1]:
        if source.startswith("Bundled"):
            with open(BUNDLED, "rb") as f:
                raw = f.read()
        else:
            up = st.file_uploader("CSV with a date column and a numeric column", type="csv")
            raw = up.getvalue() if up else None
        if raw:
            df = read_csv_bytes(raw)
            cols = list(df.columns)
            guess = next((i for i, c in enumerate(cols) if any(w in c.lower() for w in ("temp", "rain", "hujan"))),
                         1 if len(cols) > 1 else 0)
            date_col = st.selectbox("Date column", cols, index=0)
            value_col = st.selectbox("Value column", cols, index=guess)
            agg = st.radio("Combine rows of the same day by", ["Maximum", "Average", "Sum"],
                           help="Use Sum for rainfall, Maximum or Average for temperature.")
            series = daily_series(df, date_col, value_col, agg)
            if len(series) < 3:
                st.error("No valid rows. Check the date and value columns.")
                series = None
    st.header("Peak detection")
    window = st.slider("Window (± days)", 1, 60, 7)
    percent = st.slider("Minimum percentile", 0, 99, 90)

# Peaks
threshold, peak_df, peak_idx = None, None, []
if series is not None:
    threshold, peak_idx = find_peaks(series, window, percent)
    peak_df = peaks_table(series.index[peak_idx], series.to_numpy()[peak_idx])
elif source == sources[-1]:
    peak_df = peaks_table([p[0] for p in PEAKS], [p[1] for p in PEAKS])

tab1, tab2, tab3, tab4 = st.tabs(["1. Data & Peaks", "2. GCD", "3. Benchmark", "4. Why O(log(min(a, b)))"])

# =====================================================================
#  TAB 1
# =====================================================================
with tab1:
    if peak_df is None:
        st.info("Choose a data source in the sidebar. With no file, pick the C++ result to see the example run.")
    else:
        if series is not None:
            c1, c2, c3 = st.columns(3)
            c1.metric("Days", f"{len(series):,}")
            c2.metric("Peaks found", len(peak_idx))
            c3.metric("Threshold", f"{threshold:.2f}")
            fig, ax = plt.subplots(figsize=(10, 3.6))
            ax.plot(series.index, series.values, lw=0.8, label="Daily value", color="#2a7ae4")
            ax.scatter(series.index[peak_idx], series.values[peak_idx], color="#d6322c", s=22, zorder=3, label="Peaks")
            ax.set_xlabel("Date")
            ax.set_ylabel("Value")
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.caption("Result of the C++ desktop program on the Szeged hourly weather data (2006–2016): daily maximum "
                       "temperature, window ±7 days, 90th percentile.")
        st.dataframe(peak_df, hide_index=True, height=320)

# =====================================================================
#  TAB 2
# =====================================================================
with tab2:
    st.subheader("GCD of the peak intervals")
    if peak_df is None or len(peak_df) < 3:
        st.info("Need at least 2 peaks. Lower the percentile or the window, or pick a data source.")
    else:
        intervals = [int(x) for x in peak_df["Days since previous peak"].dropna()]
        gi, gr = fold_gcd(intervals, gcd_iterative), fold_gcd(intervals, gcd_recursive)
        rep = 5000
        t0 = time.perf_counter()
        for _ in range(rep):
            fold_gcd(intervals, gcd_iterative)
        t1 = time.perf_counter()
        for _ in range(rep):
            fold_gcd(intervals, gcd_recursive)
        t2 = time.perf_counter()
        a, b, c = st.columns(3)
        a.metric("Iterative GCD", gi, f"{(t1 - t0) / rep * 1e6:.1f} µs per run", delta_color="off")
        b.metric("Recursive GCD", gr, f"{(t2 - t1) / rep * 1e6:.1f} µs per run", delta_color="off")
        c.metric("Intervals", len(intervals))
        if gi == gr:
            st.success("Both implementations give the same result.")
        else:
            st.error("The results differ!")
        st.write("Intervals (days): " + ", ".join(map(str, intervals)))
        dom, cnt = dominant_period(intervals)
        if gi == 1:
            st.write("The GCD is 1: real weather peaks are irregular, so the intervals share no common divisor.")
        st.write(f"Dominant period: **{dom} days** (divides {cnt} of {len(intervals)} intervals)." if dom
                 else "No dominant period of 2 days or more (a number dividing at least half of the intervals).")

    st.divider()
    st.subheader("Try the algorithms on two numbers")
    ca, cb = st.columns(2)
    sa = ca.text_input("a", "1071")
    sb = cb.text_input("b", "462")
    if sa.isdigit() and sb.isdigit() and not (int(sa) == 0 and int(sb) == 0):
        na, nb = int(sa), int(sb)
        st.write(f"Iterative: **{gcd_iterative(na, nb)}**  ·  Recursive: **{gcd_recursive(na, nb)}**  ·  "
                 f"Steps: **{count_steps(na, nb)}**")
        tr = trace(na, nb)
        if len(tr):
            st.dataframe(tr, hide_index=True)
    else:
        st.warning("Enter two non-negative whole numbers.")

# =====================================================================
#  TAB 3
# =====================================================================
with tab3:
    st.subheader("Running time vs input size")
    cpp = pd.DataFrame(BENCH, columns=["experiment", "param", "iter_ns", "rec_ns", "avg_steps"])
    st.markdown("**Measured with the C++ desktop program** (optimization off, so the recursive version stays recursive). "
                "Both versions returned identical results in every test.")
    c1, c2 = st.columns(2)
    with c1:
        bench_chart(cpp[cpp.experiment == "A_intervals"], "A. Number of intervals", "number of intervals (log scale)", True)
    with c2:
        bench_chart(cpp[cpp.experiment == "B_magnitude"], "B. Size of a and b", "digits of a and b")
    c3, c4 = st.columns(2)
    with c3:
        bench_chart(cpp[cpp.experiment == "C_fibonacci"], "C. Worst case: Fibonacci pairs", "k  (a = F(k+1), b = F(k))")
    with c4:
        b = cpp[cpp.experiment == "B_magnitude"]
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.plot(b["param"], b["avg_steps"], "o-", color="gray")
        ax.set_title("Average number of steps (experiment B)")
        ax.set_xlabel("digits of a and b")
        ax.set_ylabel("modulo steps")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.divider()
    st.markdown("**Run the same experiments in Python on this server.** Python is much slower than C++, so compare the "
                "shape of the curves, not the nanoseconds. This takes about 20 seconds.")
    if st.button("Run Python benchmark"):
        with st.spinner("Running..."):
            res = bench_python()
        st.success("Done. Both versions gave identical results in every test." if res["match"].all()
                   else "Done, but some results differ.")
        d1, d2 = st.columns(2)
        with d1:
            bench_chart(res[res.experiment == "A_intervals"], "A (Python). Number of intervals", "number of intervals (log scale)", True)
        with d2:
            bench_chart(res[res.experiment == "B_magnitude"], "B (Python). Size of a and b", "digits of a and b")
        bench_chart(res[res.experiment == "C_fibonacci"], "C (Python). Worst case: Fibonacci pairs", "k")
        st.download_button("Download results as CSV", res.to_csv(index=False), "bench_python.csv", "text/csv")

# =====================================================================
#  TAB 4
# =====================================================================
with tab4:
    st.subheader("Why the complexity is O(log(min(a, b)))")
    st.markdown("""
Both algorithms use gcd(a, b) = gcd(b, a mod b) and stop when b = 0.

**Key fact.** For a ≥ b > 0, the remainder a mod b is always less than a/2. If b ≤ a/2, then a mod b < b ≤ a/2.
If b > a/2, then a mod b = a − b < a/2.

**Consequence.** The remainders at least halve every two steps, so the algorithm stops after at most about
2 · log₂(min(a, b)) steps. Both versions do the same sequence of modulo operations, so both are
O(log(min(a, b))) in time.
""")
    st.latex(r"r_{i+2} < \frac{r_i}{2} \;\Rightarrow\; \text{steps} \le 2\log_2\big(\min(a,b)\big) + O(1)")
    st.markdown("""
**Memory.** The iterative version uses O(1) extra memory. The recursive version uses one stack frame per step,
which is O(log(min(a, b))).

**Worst case.** Two consecutive Fibonacci numbers: gcd(F(k+1), F(k)) takes k − 1 steps, for example gcd(89, 55) takes 9
steps. Lamé's theorem: at most 5 steps per decimal digit of the smaller number.
""")
