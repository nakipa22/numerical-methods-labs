import os
import math

import numpy as np
import pandas as pd
import matplotlib
from mpmath import mp, mpf

import matplotlib.pyplot as plt

from methods import (
    grid_search, dichotomy, golden, fibonacci, brent,
    fib_numbers, fib_index, default_delta, RHO,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
TAB = os.path.join(ROOT, "report", "tables")
for d in (RES, FIG, TAB):
    os.makedirs(d, exist_ok=True)

plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "savefig.bbox": "tight"})

A0, B0 = -2.0, 2.0
C = 0.37
R = 0.4
PHI_INV = (math.sqrt(5) - 1) / 2

FUNCS = {
    "f1": (lambda x: x, -2.0, (-2.0, -2.0)),
    "f2": (lambda x: -x, -2.0, (2.0, 2.0)),
    "f3": (lambda x: (x - C) ** 2, 0.0, (C, C)),
    "f4": (lambda x: abs(x - C), 0.0, (C, C)),
    "f5": (lambda x: (x - C) ** 4, 0.0, (C, C)),
    "f6": (lambda x: max(abs(x - C) - R, 0.0) ** 2, 0.0, (C - R, C + R)),
}
EXTRA = {
    "f0": (lambda x: 1.0, 1.0, (-2.0, 2.0)),
    "(x-2)^2": (lambda x: (x - 2.0) ** 2, 0.0, (2.0, 2.0)),
}
METHODS = {"grid": grid_search, "dichotomy": dichotomy, "golden": golden, "fibonacci": fibonacci}
MC = {"grid": "C0", "dichotomy": "C1", "golden": "C2", "fibonacci": "C3"}
MNAME = {"grid": "сетка", "dichotomy": "дихотомия", "golden": "зол. сечение", "fibonacci": "Фибоначчи",
         "brent": "Брент"}


def save_tex(name, text):
    with open(os.path.join(TAB, name), "w", encoding="utf-8") as fh:
        fh.write(text)


def ex_err(x, xs):
    lo, hi = xs
    return max(lo - x, x - hi, 0.0)


def sci(v, digits=2):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    if v == 0:
        return "0"
    if 1e-3 <= abs(v) < 1e3:
        return f"{v:.{digits + 2}f}" if abs(v) < 1 else f"{v:.{digits + 1}g}"
    m, e = f"{v:.{digits - 1}e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"


def fx(v):
    return f"{v:.7f}"


def row_of(fname, f, fstar, xs, r, setting):
    if r.reason == "превышен лимит":
        return dict(f=fname, method=r.method, setting=setting, nf=r.nf_theory, L=float("nan"), x=float("nan"),
                    Ex=float("nan"), Ef=float("nan"), reason=r.reason, iters=0)
    return dict(f=fname, method=r.method, setting=setting, nf=r.nf, L=r.L, x=r.x,
                Ex=ex_err(r.x, xs), Ef=f(r.x) - fstar, reason=r.reason, iters=r.iters)


def tex_rows(df, setting_fmt):
    lines = []
    prev = None
    for r in df.itertuples():
        if prev is not None and r.f != prev:
            lines.append("\\midrule")
        prev = r.f
        nf = f"{int(r.nf)}" if r.reason != "превышен лимит" else f"({int(r.nf)})"
        x = "--" if math.isnan(r.x) else fx(r.x)
        lines.append(f"{r.f} & {MNAME[r.method]} & {setting_fmt(r.setting)} & {nf} & {sci(r.L)} & {x} & "
                     f"{sci(r.Ex)} & {sci(r.Ef)} & {r.reason} \\\\")
    return "\n".join(lines) + "\n"


def task3():
    f = FUNCS["f3"][0]
    eps = 1e-6
    runs = {
        "dichotomy δ=1e-2": dichotomy(f, A0, B0, eps=0, delta=1e-2, max_iter=25),
        "dichotomy δ=1e-4": dichotomy(f, A0, B0, eps=0, delta=1e-4, max_iter=25),
        "golden": golden(f, A0, B0, eps=eps),
        "fibonacci": fibonacci(f, A0, B0, eps=eps),
    }
    rows = []
    for name, r in runs.items():
        L = [h["b"] - h["a"] for h in r.history]
        for k in range(len(L)):
            rows.append(dict(run=name, k=k, L=L[k], r=L[k] / L[k - 1] if k > 0 else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "task3_lengths.csv"), index=False)

    L0 = B0 - A0
    M = fib_index(L0, eps, default_delta(eps))
    F = fib_numbers(M)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    styles = {"dichotomy δ=1e-2": "C0", "dichotomy δ=1e-4": "C3", "golden": "C1", "fibonacci": "C2"}
    labels = {"dichotomy δ=1e-2": "дихотомия, δ = 1e-2", "dichotomy δ=1e-4": "дихотомия, δ = 1e-4",
              "golden": "золотое сечение", "fibonacci": f"Фибоначчи, M = {M}"}
    for name, col in styles.items():
        d = df[df.run == name]
        axs[0].semilogy(d.k, d.L, "o", ms=3, color=col, label=labels[name])
        axs[1].plot(d.k, d.r, "o-", ms=3, lw=0.8, color=col, label=labels[name])
    k = np.arange(0, 26)
    for delta, col in ((1e-2, "C0"), (1e-4, "C3")):
        axs[0].semilogy(k, (L0 - delta) / 2.0 ** k + delta, "-", lw=0.8, color=col)
        kk = np.arange(1, 26)
        Lk = (L0 - delta) / 2.0 ** kk + delta
        Lk1 = (L0 - delta) / 2.0 ** (kk - 1) + delta
        axs[1].plot(kk, Lk / Lk1, "-", lw=0.6, color=col, alpha=0.6)
    kg = np.arange(0, 33)
    axs[0].semilogy(kg, L0 * PHI_INV ** kg, "-", lw=0.8, color="C1")
    kf = np.arange(0, M - 1)
    axs[0].semilogy(kf, [L0 * F[M - j] / F[M] for j in kf], "--", lw=0.8, color="C2")
    axs[1].axhline(PHI_INV, color="gray", lw=0.6, ls=":")
    axs[1].axhline(0.5, color="gray", lw=0.6, ls=":")
    axs[0].set_xlabel("номер итерации k")
    axs[0].set_ylabel("L_k")
    axs[0].set_title("Длина интервала (точки — расчёт, линии — формулы)")
    axs[1].set_xlabel("номер итерации k")
    axs[1].set_ylabel("r_k = L_k / L_{k-1}")
    axs[1].set_title("Отношение соседних длин")
    axs[1].set_ylim(0.4, 1.02)
    for ax in axs:
        ax.grid(True, which="both", alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "task3_lengths.pdf"))

    g = df[df.run == "golden"].r.dropna()
    fb = df[df.run == "fibonacci"]
    fibrat = [F[m - 1] / F[m] for m in range(M, 2, -1)]
    d2 = df[df.run == "dichotomy δ=1e-2"]
    d4 = df[df.run == "dichotomy δ=1e-4"]
    summary = dict(golden_r_min=g.min(), golden_r_max=g.max(), M=M, F_M=F[M],
                   fib_r=list(fb.r.dropna().round(6)), fib_theory=[round(v, 6) for v in fibrat],
                   d2_r=list(d2.r.dropna().round(4)), d4_r=list(d4.r.dropna().round(4)),
                   d2_L=list(d2.L), d4_L=list(d4.L))
    with open(os.path.join(RES, "task3_summary.txt"), "w") as fh:
        for kk, v in summary.items():
            fh.write(f"{kk}: {v}\n")
    fr = fb.r.dropna().values
    lines = []
    for j in range(len(fr)):
        m = M - j
        th = F[m - 1] / F[m] if m >= 3 else float("nan")
        th_s = f"{th:.6f}" if m >= 3 else "$1/2+\\delta/L$"
        lines.append(f"{j + 1} & {m} & {fr[j]:.6f} & {th_s} \\\\")
    sel = list(range(0, 4)) + ["dots"] + list(range(len(lines) - 4, len(lines)))
    out = []
    for s in sel:
        out.append("\\multicolumn{4}{c}{$\\vdots$} \\\\" if s == "dots" else lines[s])
    save_tex("fib_ratios.tex", "\n".join(out) + "\n")
    save_tex("dich_ratios.tex", "\n".join(
        f"{k} & {d2.L.iloc[k]:.6f} & {d2.r.iloc[k]:.4f} & {d4.L.iloc[k]:.6f} & {d4.r.iloc[k]:.4f} \\\\"
        for k in (1, 2, 3, 5, 8, 10, 15, 20, 25)) + "\n")
    print(summary)


def task4_eps():
    rows = []
    for fname, (f, fstar, xs) in FUNCS.items():
        for mname, meth in METHODS.items():
            for eps in (1e-2, 1e-4, 1e-6):
                r = meth(f, A0, B0, eps=eps)
                rows.append(row_of(fname, f, fstar, xs, r, eps))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "task4_eps.csv"), index=False)
    save_tex("task4_eps.tex", tex_rows(df, lambda s: f"$10^{{{int(round(math.log10(s)))}}}$"))

    rows = []
    for fname, (f, fstar, xs) in EXTRA.items():
        for mname, meth in METHODS.items():
            r = meth(f, A0, B0, eps=1e-4)
            rows.append(row_of(fname, f, fstar, xs, r, 1e-4))
    dx = pd.DataFrame(rows)
    dx.to_csv(os.path.join(RES, "task4_extra.csv"), index=False)
    save_tex("task4_extra.tex", tex_rows(dx, lambda s: f"$10^{{{int(round(math.log10(s)))}}}$").replace(
        "(x-2)^2 &", "$(x-2)^2$ &"))
    print(df.to_string())
    print(dx.to_string())
    return df


def task4_budget():
    rows = []
    for fname in ("f3", "f6"):
        f, fstar, xs = FUNCS[fname]
        for mname, meth in METHODS.items():
            for N in (10, 20, 40):
                r = meth(f, A0, B0, budget=N)
                assert r.nf <= N
                rows.append(row_of(fname, f, fstar, xs, r, N))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "task4_budget.csv"), index=False)
    save_tex("task4_budget.tex", tex_rows(df, lambda s: f"{int(s)}"))
    print(df.to_string())
    return df


def task4_plots(de, db):
    L0 = B0 - A0
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    mk = {"grid": "s", "dichotomy": "o", "golden": "^", "fibonacci": "D"}
    d = de[de.f == "f3"]
    ax = axs[0, 0]
    for m in METHODS:
        dm = d[d.method == m]
        ax.loglog(dm.setting, dm.nf, mk[m] + "-", color=MC[m], label=MNAME[m])
        lim = dm[dm.reason == "превышен лимит"]
        if len(lim):
            ax.loglog(lim.setting, lim.nf, mk[m], mfc="white", ms=9, color="C0")
    ax.axhline(1e5, color="gray", ls=":", lw=0.8)
    ax.text(1.2e-6, 1.3e5, "лимит 10^5", fontsize=8, color="gray")
    ax.invert_xaxis()
    ax.set_xlabel("требуемая точность ε_x")
    ax.set_ylabel("N_f")
    ax.set_title("Затраты от точности (f3; пустой маркер — теор. число узлов)")

    both = pd.concat([de[(de.f == "f3") & (de.reason != "превышен лимит")], db[db.f == "f3"]])
    ax = axs[0, 1]
    for m in METHODS:
        dm = both[both.method == m].sort_values("nf")
        ax.loglog(dm.nf, dm.L, mk[m], color=MC[m], label=MNAME[m])
    n = np.arange(5, 60)
    ax.loglog(n, L0 * 2.0 ** (-(n - 3) / 2), "C1-", lw=0.7, label="дихотомия: L0·2^{-(N-3)/2}")
    ax.loglog(n, L0 * PHI_INV ** (n - 4), "C2-", lw=0.7, label="зол. сечение: L0·0.618^{N-4}")
    F = fib_numbers(70)
    ax.loglog(n, [L0 / F[k - 3] for k in n], "C3--", lw=0.7, label="Фибоначчи: L0/F_{N-3}")
    nn = np.logspace(1, 5, 30)
    ax.loglog(nn, 2 * L0 / (nn - 2), "C0-", lw=0.7, label="сетка: 2L0/(N-2)")
    ax.set_xlabel("N_f")
    ax.set_ylabel("итоговая длина L")
    ax.set_title("Итоговая длина интервала от затрат (f3)")
    ax.legend(fontsize=7)

    for ax, col, title in ((axs[1, 0], "Ex", "Ошибка по x от затрат (f3)"), (axs[1, 1], "Ef", "Ошибка по f от затрат (f3)")):
        bb = pd.concat([de[(de.f == "f3") & (de.reason != "превышен лимит")], db[db.f == "f3"]])
        for m in METHODS:
            dm = bb[bb.method == m].sort_values("nf")
            ax.loglog(dm.nf, dm[col], mk[m] + "-", ms=5, lw=0.8, color=MC[m], label=MNAME[m])
        ax.set_xlabel("N_f")
        ax.set_ylabel("E_x" if col == "Ex" else "E_f")
        ax.set_title(title)
        ax.legend(fontsize=8)
    for ax in axs.flat:
        ax.grid(True, which="both", alpha=0.3)
    axs[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "task4_costs.pdf"))


def g_fun(x):
    return min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15)


def task5():
    rows = []
    hist_rows = []
    first_bad = []
    for (lo, hi) in ((-2.0, 2.0), (0.5, 2.0)):
        for mname, meth in METHODS.items():
            r = meth(g_fun, lo, hi, eps=1e-4)
            rows.append(dict(interval=f"[{lo}, {hi}]", method=mname, nf=r.nf, L=r.L, x=r.x,
                             Ex=abs(r.x - 1.2), Ef=g_fun(r.x), reason=r.reason))
            bad = None
            for h in r.history:
                hist_rows.append(dict(interval=f"[{lo}, {hi}]", method=mname, **h))
                if bad is None and not (h["a"] <= 1.2 <= h["b"]):
                    bad = h
            if bad is not None:
                first_bad.append(dict(interval=f"[{lo}, {hi}]", method=mname, **bad))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "task5_results.csv"), index=False)
    pd.DataFrame(hist_rows).to_csv(os.path.join(RES, "task5_history.csv"), index=False)
    fb = pd.DataFrame(first_bad)
    fb.to_csv(os.path.join(RES, "task5_first_bad.csv"), index=False)
    print(df.to_string())
    print(fb.to_string())

    lines = []
    prev = None
    for r in df.itertuples():
        if prev is not None and r.interval != prev:
            lines.append("\\midrule")
        prev = r.interval
        lines.append(f"${r.interval}$ & {MNAME[r.method]} & {r.nf} & {sci(r.L)} & {fx(r.x)} & {sci(r.Ex)} & "
                     f"{sci(r.Ef)} & {r.reason} \\\\")
    save_tex("task5_results.tex", "\n".join(lines) + "\n")
    lines = []
    for r in fb.itertuples():
        lines.append(f"{MNAME[r.method]} & {r.k} & {r.c:.6f} & {r.d:.6f} & {r.fc:.6f} & {r.fd:.6f} & "
                     f"$[{r.a:.4f},\\ {r.b:.4f}]$ \\\\")
    save_tex("task5_first_bad.tex", "\n".join(lines) + "\n")

    hd = pd.DataFrame(hist_rows)
    lines = []
    for m in ("dichotomy", "golden", "fibonacci"):
        h = hd[(hd.interval == "[-2.0, 2.0]") & (hd.method == m)]
        for r in h.head(5).itertuples():
            if r.k == 0:
                lines.append(f"{MNAME[m]} & 0 & -- & -- & -- & -- & $[{r.a:.4f},\\ {r.b:.4f}]$ \\\\")
            else:
                lines.append(f" & {r.k} & {r.c:.6f} & {r.d:.6f} & {r.fc:.6f} & {r.fd:.6f} & $[{r.a:.6f},\\ {r.b:.6f}]$ \\\\")
        last = h.iloc[-1]
        lines.append(f" & $\\vdots$ & & & & & \\\\")
        lines.append(f" & {int(last.k)} & & & & & $[{last.a:.6f},\\ {last.b:.6f}]$ \\\\")
        lines.append("\\midrule")
    save_tex("task5_history.tex", "\n".join(lines[:-1]) + "\n")

    xr = np.linspace(0.5, 2, 1001)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    axs[0].plot(xr, [g_fun(x) for x in xr], "k-")
    axs[0].plot([1.2], [0], "ro", label="минимум x = 1.2")
    axs[0].set_xlabel("x")
    axs[0].set_ylabel("g(x)")
    axs[0].set_title("g(x) на [0.5, 2]: здесь g(x) = (x − 1.2)²")
    axs[0].legend(fontsize=8)
    axs[0].grid(alpha=0.3)
    for i, m in enumerate(("dichotomy", "golden", "fibonacci")):
        h = hd[(hd.interval == "[0.5, 2.0]") & (hd.method == m)].head(12)
        off = (i - 1) * 0.2
        for r in h.itertuples():
            axs[1].plot([r.a, r.b], [r.k + off, r.k + off], "-", color=f"C{i}", lw=2,
                        label=MNAME[m] if r.k == 0 else None)
    axs[1].axvline(1.2, color="r", ls="--", lw=0.8, label="x = 1.2")
    axs[1].invert_yaxis()
    axs[1].set_xlabel("x")
    axs[1].set_ylabel("номер итерации k")
    axs[1].set_title("Интервалы [a_k, b_k] на [0.5, 2] (первые 12 шагов)")
    axs[1].legend(fontsize=8)
    axs[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "task5_g_right.pdf"))

    xs = np.linspace(-2, 2, 2001)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    axs[0].plot(xs, [g_fun(x) for x in xs], "k-")
    axs[0].axvspan(0.5, 2, color="C2", alpha=0.12, label="отрезок [0.5, 2]")
    axs[0].plot([1.2], [0], "ro", label="глобальный минимум x = 1.2")
    axs[0].plot([-0.8], [0.15], "bo", label="локальный минимум x = -0.8")
    axs[0].axvline(0.1625, color="gray", ls=":", lw=0.8)
    axs[0].text(0.19, 1.45, "x = 0.1625", fontsize=8, color="gray")
    axs[0].set_xlabel("x")
    axs[0].set_ylabel("g(x)")
    axs[0].set_title("g(x) = min{(x-1.2)², (x+0.8)² + 0.15}")
    axs[0].legend(fontsize=8)
    axs[0].grid(alpha=0.3)
    for i, m in enumerate(("dichotomy", "golden", "fibonacci")):
        h = hd[(hd.interval == "[-2.0, 2.0]") & (hd.method == m)].head(12)
        off = (i - 1) * 0.2
        for r in h.itertuples():
            axs[1].plot([r.a, r.b], [r.k + off, r.k + off], "-", color=f"C{i}", lw=2,
                        label=MNAME[m] if r.k == 0 else None)
    axs[1].axvline(1.2, color="r", ls="--", lw=0.8, label="x = 1.2")
    axs[1].axvline(-0.8, color="b", ls="--", lw=0.8, label="x = -0.8")
    axs[1].invert_yaxis()
    axs[1].set_xlabel("x")
    axs[1].set_ylabel("номер итерации k")
    axs[1].set_title("Интервалы [a_k, b_k] на [-2, 2] (первые 12 шагов)")
    axs[1].legend(fontsize=8)
    axs[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "task5_g.pdf"))


def task6():
    mp.dps = 80
    mC = mpf(C)
    exact_f = {"f3": lambda x: (mpf(x) - mC) ** 2, "f5": lambda x: (mpf(x) - mC) ** 4}
    rows = []
    cmp_rows = []
    for fname in ("f3", "f5"):
        f, fstar, xs = FUNCS[fname]
        ref = golden(f, A0, B0, eps=1e-6)
        ref_dec = [h["fc"] <= h["fd"] for h in ref.history[1:]]
        for A in (1e-12, 1.0, 1e12):
            for B in (0.0, 1e16):
                ft = lambda x, A=A, B=B: A * f(x) + B
                r = golden(ft, A0, B0, eps=1e-6)
                dec = [h["fc"] <= h["fd"] for h in r.history[1:]]
                ties = sum(1 for h in r.history[1:] if h["fc"] == h["fd"])
                first = next((i for i, (p, q) in enumerate(zip(dec, ref_dec)) if p != q), None)
                n_diff = sum(1 for p, q in zip(dec, ref_dec) if p != q)
                if first is not None:
                    h = r.history[first + 1]
                    ec = mpf(A) * exact_f[fname](h["c"]) + mpf(B)
                    ed = mpf(A) * exact_f[fname](h["d"]) + mpf(B)
                    cmp_rows.append(dict(f=fname, A=A, B=B, k=first + 1, c=h["c"], d=h["d"], fc=h["fc"], fd=h["fd"],
                                         float_dec="fc<=fd" if h["fc"] <= h["fd"] else "fc>fd",
                                         exact_dec="fc<=fd" if ec <= ed else "fc>fd",
                                         exact_diff=float(ec - ed)))
                rows.append(dict(f=fname, A=A, B=B, x=r.x, L=r.L, nf=r.nf, iters=r.iters, reason=r.reason,
                                 Ex=ex_err(r.x, xs), Ef=f(r.x) - fstar, ties=ties, first_diff=first + 1 if first is not None else None,
                                 n_diff=n_diff, same_x=r.x == ref.x))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "task6_scaling.csv"), index=False)
    cm = pd.DataFrame(cmp_rows)
    cm.to_csv(os.path.join(RES, "task6_first_diff.csv"), index=False)
    print(df.to_string())
    print(cm.to_string())

    def pw(v):
        if v == 0:
            return "0"
        if v == 1:
            return "1"
        return f"$10^{{{int(round(math.log10(v)))}}}$"

    lines = []
    prev = None
    for r in df.itertuples():
        if prev is not None and r.f != prev:
            lines.append("\\midrule")
        prev = r.f
        fd = "--" if pd.isna(r.first_diff) else str(int(r.first_diff))
        lines.append(f"{r.f} & {pw(r.A)} & {pw(r.B)} & {fx(r.x)} & {sci(r.L)} & {r.nf} & {r.ties} & {fd} & "
                     f"{sci(r.Ex)} & {sci(r.Ef)} \\\\")
    save_tex("task6.tex", "\n".join(lines) + "\n")
    def cmp_tex(t):
        return t.replace("<=", "$\\le$").replace(">", "$>$")

    lines = []
    for r in cm.itertuples():
        lines.append(f"{r.f} & {pw(r.A)} & {pw(r.B)} & {r.k} & {r.c:.6f} & {r.d:.6f} & "
                     f"{cmp_tex(r.float_dec)} & "
                     f"{cmp_tex(r.exact_dec)} & {sci(r.exact_diff)} \\\\")
    save_tex("task6_cmp.tex", "\n".join(lines) + "\n")


def task7():
    rows = []
    for fname in ("f3", "f4", "f5"):
        f, fstar, xs = FUNCS[fname]
        for eps in (1e-4, 1e-6):
            g = golden(f, A0, B0, eps=eps)
            b = brent(f, A0, B0, eps)
            for r in (g, b):
                rows.append(dict(f=fname, eps=eps, method=r.method, nf=r.nf, iters=r.iters, L=r.L, x=r.x,
                                 Ex=ex_err(r.x, xs), Ef=f(r.x) - fstar, reason=r.reason,
                                 par=r.steps.count("parabolic") if r.method == "brent" else None,
                                 gold=r.steps.count("golden") if r.method == "brent" else None,
                                 seq="".join("P" if s == "parabolic" else "G" for s in r.steps)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "task7_brent.csv"), index=False)
    print(df.to_string())
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, fname in zip(axs, ("f3", "f4", "f5")):
        f, fstar, xs = FUNCS[fname]
        r = brent(f, A0, B0, 1e-6)
        h = r.history[1:]
        k = np.array([e["k"] for e in h])
        du = np.array([max(abs(e["u"] - C), 1e-17) for e in h])
        L = np.array([e["b"] - e["a"] for e in h])
        par = np.array([e["kind"] == "parabolic" for e in h])
        ax.semilogy(k, L, "k-", lw=0.8, label="длина [a, b]")
        ax.semilogy(k[par], du[par], "o", color="C0", label="параболический шаг")
        ax.semilogy(k[~par], du[~par], "s", color="C1", label="шаг золотого сечения")
        ax.axhline(1e-6, color="gray", ls=":", lw=0.8)
        ax.set_title(f"{fname}, ε = 1e-6")
        ax.set_xlabel("номер шага k")
        ax.grid(True, which="both", alpha=0.3)
    axs[0].set_ylabel("|u_k − 0.37| (точки), b − a (линия)")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "task7_brent_steps.pdf"))

    lines = []
    prev = None
    for r in df.itertuples():
        if prev is not None and r.f != prev:
            lines.append("\\midrule")
        prev = r.f
        st = f"{int(r.par)} / {int(r.gold)}" if r.method == "brent" else "--"
        reason = "$\\max(x-a,b-x)\\le\\varepsilon_x$" if r.method == "brent" else "$L\\le2\\varepsilon_x$"
        lines.append(f"{r.f} & $10^{{{int(round(math.log10(r.eps)))}}}$ & {MNAME[r.method]} & {r.nf} & {r.iters} & "
                     f"{st} & {sci(r.L)} & {sci(r.Ex)} & {sci(r.Ef)} & {reason} \\\\")
    save_tex("task7.tex", "\n".join(lines) + "\n")
    seq = df[df.method == "brent"][["f", "eps", "seq"]]
    save_tex("task7_seq.tex", "\n".join(
        f"{r.f} & $10^{{{int(round(math.log10(r.eps)))}}}$ & \\texttt{{{r.seq}}} \\\\" for r in seq.itertuples()) + "\n")


if __name__ == "__main__":
    task3()
    de = task4_eps()
    db = task4_budget()
    task4_plots(de, db)
    task5()
    task6()
    task7()
    plt.show()
