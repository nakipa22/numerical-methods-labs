import os
import time
import random
import math

import numpy as np
import pandas as pd
import matplotlib

import matplotlib.pyplot as plt

from counting import (
    count_naive, count_fastpow, count_iter,
    count_sp_naive, count_sp_fastpow, count_sp_iter, sparse_set,
    mults_naive, mults_fastpow, mults_iter, mults_binpow,
    perturbations, kappa_lab,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
TAB = os.path.join(ROOT, "report", "tables")
for d in (RES, FIG, TAB):
    os.makedirs(d, exist_ok=True)

plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "savefig.bbox": "tight"})

SEED = 2026
TIME_LIMIT = 60.0


def save_tex(name, text):
    with open(os.path.join(TAB, name), "w", encoding="utf-8") as fh:
        fh.write(text)


def fmt_t(t):
    if t is None:
        return "--"
    if t < 1e-3:
        return f"{t:.2e}"
    return f"{t:.4f}" if t < 1 else f"{t:.2f}"


def measure(fn, args, repeats=3, warmup=False, min_total=0.0):
    """Минимум времени по запускам.

    warmup=True: один пробный запуск до замера (процессор успевает выйти на рабочую частоту).
    min_total: повторять, пока суммарное время не наберёт min_total секунд (но не меньше repeats раз),
    чтобы короткие замеры (доли миллисекунды) не зависели от случайных задержек.
    """
    res = fn(*args) if warmup else None
    best = math.inf
    total = 0.0
    n = 0
    while n < repeats or total < min_total:
        t0 = time.perf_counter()
        res = fn(*args)
        dt = time.perf_counter() - t0
        best = min(best, dt)
        total += dt
        n += 1
    return best, res


def check_table():
    pts = [(2, 7, 4, 2), (2, 7, 3, 0), (3, 11, 1, 1), (0, 7, 0, 1), (0, 7, 1, 1)]
    rows = []
    for a, b, c, given in pts:
        n1, n2, n3 = count_naive(a, b, c), count_fastpow(a, b, c), count_iter(a, b, c)
        sols = [y for y in range(b) if pow(a, y, b) == c]
        rows.append(dict(a=a, b=b, c=c, given=given, naive=n1, fastpow=n2, iter=n3, solutions=sols))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "check_table.csv"), index=False)
    lines = []
    for r in rows:
        sol = ", ".join(map(str, r["solutions"])) if r["solutions"] else "нет"
        lines.append(f"{r['a']} & {r['b']} & {r['c']} & {r['given']} & {r['naive']} & {r['fastpow']} & {r['iter']} & {sol} \\\\")
    save_tex("check_table.tex", "\n".join(lines) + "\n")
    print(df)


def mult_counts():
    rows = []
    for b in (100, 1000, 10**4):
        ys = sparse_set(b)
        rows.append(dict(b=b, naive=mults_naive(b), fastpow=mults_fastpow(b), iter=mults_iter(b),
                         blog=b * math.log2(b), sp_naive=sum(ys), sp_fastpow=sum(mults_binpow(y) for y in ys),
                         sp_iter=b, k=len(ys)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "mult_counts.csv"), index=False)
    lines = [f"{r['b']} & {r['naive']} & {r['fastpow']} & {r['iter']} & {r['sp_naive']} & {r['sp_fastpow']} & {r['sp_iter']} \\\\"
             for r in rows]
    save_tex("mult_counts.tex", "\n".join(lines) + "\n")
    print(df)


def timing_full():
    bs = [100, 300, 1000, 3000, 10**4]
    rows = []
    for b in bs:
        tn, rn = measure(count_naive, (2, b, 1), warmup=True, min_total=0.2)
        tf, rf = measure(count_fastpow, (2, b, 1), warmup=True, min_total=0.2)
        ti, ri = measure(count_iter, (2, b, 1), warmup=True, min_total=0.2)
        assert rn == rf == ri
        rows.append(dict(b=b, N=rn, naive=tn, fastpow=tf, iter=ti))
        print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "timing_full.csv"), index=False)

    lb = np.log10(df["b"].values)
    slopes = {}
    for col in ("naive", "fastpow", "iter"):
        lt = np.log10(df[col].values)
        k_all = np.polyfit(lb, lt, 1)[0]
        k_big = np.polyfit(lb[2:], lt[2:], 1)[0]
        slopes[col] = (k_all, k_big)
    ratio = df["naive"].iloc[-1] / df["iter"].iloc[-1]
    c2 = df["naive"].iloc[-1] / 1e8
    t_extr = c2 * 1e10
    t_extr_fit = 10 ** np.polyval(np.polyfit(lb[2:], np.log10(df["naive"].values[2:]), 1), 5)

    lines = [f"{int(r.b)} & {fmt_t(r.naive)} & {fmt_t(r.fastpow)} & {fmt_t(r.iter)} & {r.naive / r.iter:.0f} \\\\"
             for r in df.itertuples()]
    save_tex("timing_full.tex", "\n".join(lines) + "\n")
    save_tex("slopes.tex", "\n".join(
        f"\\texttt{{count\\_{k}}} & {v[0]:.2f} & {v[1]:.2f} \\\\" for k, v in slopes.items()) + "\n")
    with open(os.path.join(RES, "timing_summary.txt"), "w") as fh:
        fh.write(f"slopes {slopes}\nratio_naive_iter_1e4 {ratio:.1f}\n"
                 f"extrapolation_naive_1e5_c2 {t_extr:.1f}\nextrapolation_naive_1e5_fit {t_extr_fit:.1f}\n")
    print(slopes, ratio, t_extr, t_extr_fit)

    b = df["b"].values.astype(float)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    styles = {"naive": ("o-", "count_naive"), "fastpow": ("s-", "count_fastpow"), "iter": ("^-", "count_iter")}
    for col, (st, lab) in styles.items():
        ax.loglog(b, df[col], st, label=f"{lab} (наклон {slopes[col][1]:.2f})")
    bb = np.array([80, 1.3e4])
    ax.loglog(bb, df["naive"].iloc[-1] * (bb / 1e4) ** 2, "k--", lw=0.8, label="опорная прямая, наклон 2")
    ax.loglog(bb, df["iter"].iloc[-1] * (bb / 1e4) ** 1, "k:", lw=0.8, label="опорная прямая, наклон 1")
    ax.loglog(bb, df["fastpow"].iloc[-1] * (bb / 1e4) ** 1, "k:", lw=0.8)
    ax.set_xlabel("b")
    ax.set_ylabel("время, с")
    ax.set_title("Время работы от b (a = 2, c = 1), логарифмические оси")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIG, "timing_loglog.pdf"))

    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
    axs[0].semilogx(b, df["naive"] / b ** 2 * 1e9, "o-")
    axs[0].set_title("count_naive: t / b²")
    axs[0].set_ylabel("нс")
    axs[1].semilogx(b, df["fastpow"] / (b * np.log2(b)) * 1e9, "s-", color="C1")
    axs[1].set_title("count_fastpow: t / (b log₂ b)")
    axs[2].semilogx(b, df["iter"] / b * 1e9, "^-", color="C2")
    axs[2].set_title("count_iter: t / b")
    for ax in axs:
        ax.set_xlabel("b")
        ax.grid(True, which="both", alpha=0.3)
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "timing_normalized.pdf"))
    return df


def N_table(bmax):
    tab = {}
    for b in range(2, bmax + 1):
        for a in range(b):
            cnt = [0] * b
            r = 1 % b
            for _ in range(b):
                cnt[r] += 1
                r = r * a % b
            tab[(a, b)] = cnt
    return tab


def task_tables():
    T = N_table(18)
    N = lambda a, b, c: T[(a, b)][c]
    rows = []
    for b in (7, 11, 13, 17):
        for a in (2, 3, 5):
            for c in range(b):
                rows.append(dict(a=a, b=b, c=c, N=N(a, b, c),
                                 Nc1=N(a, b, (c + 1) % b),
                                 Na_m=N((a - 1) % b, b, c), Na_p=N((a + 1) % b, b, c),
                                 Nb_m=N(a % (b - 1), b - 1, c % (b - 1)), Nb_p=N(a % (b + 1), b + 1, c % (b + 1))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "tables_b7_17.csv"), index=False)
    assert all(count_iter(r.a, r.b, r.c) == r.N for r in df.itertuples())

    lines = []
    for r in df.itertuples():
        mark = lambda v: f"\\textbf{{{v}}}" if v != r.N else f"{v}"
        lines.append(f"{r.a} & {r.b} & {r.c} & {r.N} & {mark(r.Nc1)} & {mark(r.Na_m)} & {mark(r.Na_p)} & {mark(r.Nb_m)} & {mark(r.Nb_p)} \\\\")
    save_tex("big_table.tex", "\n".join(lines) + "\n")

    stats = []
    pert_q = {
        "c+1": lambda a, b, c: (a, b, (c + 1) % b),
        "a-1": lambda a, b, c: ((a - 1) % b, b, c),
        "a+1": lambda a, b, c: ((a + 1) % b, b, c),
        "b-1": lambda a, b, c: (a % (b - 1), b - 1, c % (b - 1)),
        "b+1": lambda a, b, c: (a % (b + 1), b + 1, c % (b + 1)),
    }
    for col, name in (("Nc1", "c+1"), ("Na_m", "a-1"), ("Na_p", "a+1"), ("Nb_m", "b-1"), ("Nb_p", "b+1")):
        d = (df[col] - df["N"]).abs()
        S = []
        for r in df.itertuples():
            p = (r.a, r.b, r.c)
            q = pert_q[name](*p)
            den = max(abs(qi - pi) / max(abs(pi), 1) for pi, qi in zip(p, q))
            S.append(abs(getattr(r, col) - r.N) / max(r.N, 1) / den)
        S = np.array(S)
        stats.append(dict(pert=name, frac_changed=(d > 0).mean(), mean_abs=d.mean(), max_abs=d.max(),
                          mean_S=S.mean(), max_S=S.max()))
    st = pd.DataFrame(stats)
    st.to_csv(os.path.join(RES, "perturbation_stats.csv"), index=False)
    save_tex("pert_stats.tex", "\n".join(
        f"${r.pert}$ & {r.frac_changed:.2f} & {r.mean_abs:.2f} & {r.max_abs} & {r.mean_S:.2f} & {r.max_S:.1f} \\\\"
        for r in st.itertuples()) + "\n")
    print(st)

    jumps = df.assign(d=(df.Nc1 - df.N).abs()).sort_values("d", ascending=False).head(5)
    jumps.to_csv(os.path.join(RES, "jumps_c.csv"), index=False)
    print(jumps)

    key = set()
    for col in ("Nc1", "Na_m", "Na_p", "Nb_m", "Nb_p"):
        d = (df[col] - df["N"]).abs()
        for i in d.sort_values(ascending=False, kind="stable").index[:3]:
            key.add(i)
    kd = df.loc[sorted(key)]
    kd.to_csv(os.path.join(RES, "tables_key_rows.csv"), index=False)
    lines = []
    for r in kd.itertuples():
        mark = lambda v: f"\\textbf{{{v}}}" if v != r.N else f"{v}"
        lines.append(f"{r.a} & {r.b} & {r.c} & {r.N} & {mark(r.Nc1)} & {mark(r.Na_m)} & {mark(r.Na_p)} & {mark(r.Nb_m)} & {mark(r.Nb_p)} \\\\")
    save_tex("key_table.tex", "\n".join(lines) + "\n")
    return df


def kappa_details(a, b, c):
    out = []
    n0 = count_iter(a, b, c)
    for name, q in perturbations(a, b, c):
        nq = count_iter(*q)
        den = max(abs(qi - pi) / max(abs(pi), 1) for pi, qi in zip((a, b, c), q))
        s = abs(nq - n0) / max(n0, 1) / den
        out.append((name, q, nq, den, s))
    return n0, out


def task_kappa10():
    rng = random.Random(SEED)
    pts = []
    while len(pts) < 10:
        b = rng.randint(5, 50)
        a = rng.randrange(b)
        c = rng.randrange(b)
        if (a, b, c) not in pts:
            pts.append((a, b, c))
    rows = []
    for p in pts:
        k, arg = kappa_lab(*p)
        rows.append(dict(a=p[0], b=p[1], c=p[2], N=count_iter(*p), kappa=k, arg=arg))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "kappa10.csv"), index=False)
    lines = [f"{r.a} & {r.b} & {r.c} & {r.N} & {r.kappa:.2f} & {('$' + r.arg + '$') if isinstance(r.arg, str) else '--'} \\\\" for r in df.itertuples()]
    save_tex("kappa10.tex", "\n".join(lines) + "\n")
    print(df)
    det = []
    for r in (df.loc[df.kappa.idxmax()], df[df.N > 0].iloc[0], df[df.N == 0].iloc[0]):
        n0, out = kappa_details(int(r.a), int(r.b), int(r.c))
        det.append(((int(r.a), int(r.b), int(r.c)), n0, out))
    lines = []
    for p, n0, out in det:
        for name, q, nq, den, s in out:
            lines.append(f"({p[0]}, {p[1]}, {p[2]}) & {n0} & ${name}$ & ({q[0]}, {q[1]}, {q[2]}) & {nq} & {den:.4f} & {s:.2f} \\\\")
        lines.append("\\midrule")
    save_tex("kappa_details.tex", "\n".join(lines[:-1]) + "\n")
    return df


def task_zero_points():
    found = []
    for b in range(5, 30):
        for a in range(b):
            for c in range(b):
                if count_iter(a, b, c) != 0:
                    continue
                for name, q in perturbations(a, b, c):
                    nq = count_iter(*q)
                    if nq > 0 and name[0] not in {x[1][0] for x in found}:
                        den = max(abs(qi - pi) / max(abs(pi), 1) for pi, qi in zip((a, b, c), q))
                        found.append(((a, b, c), name, q, nq, den, nq / 1 / den))
                        break
                if len(found) == 3:
                    break
            if len(found) == 3:
                break
        if len(found) == 3:
            break
    lines = [f"({p[0]}, {p[1]}, {p[2]}) & ${name}$ & ({q[0]}, {q[1]}, {q[2]}) & 0 & {nq} & $+\\infty$ & {den:.4f} & {s:.2f} \\\\"
             for p, name, q, nq, den, s in found]
    save_tex("zero_points.tex", "\n".join(lines) + "\n")
    pd.DataFrame([dict(p=f[0], pert=f[1], q=f[2], Nq=f[3], den=f[4], S_reg=f[5]) for f in found]).to_csv(
        os.path.join(RES, "zero_points.csv"), index=False)
    print(found)


def task_study50():
    T = N_table(51)
    N = lambda a, b, c: T[(a, b)][c]
    rows = []
    for b in range(2, 51):
        for a in range(b):
            for c in range(b):
                n0 = N(a, b, c)
                ch = {"a": False, "b": False, "c": False}
                kap = 0.0
                arg = None
                n_valid = 0
                for name, q in perturbations(a, b, c):
                    n_valid += 1
                    nq = N(*q)
                    den = max(abs(qi - pi) / max(abs(pi), 1) for pi, qi in zip((a, b, c), q))
                    if nq != n0:
                        ch[name[0]] = True
                    if den > 0:
                        s = abs(nq - n0) / max(n0, 1) / den
                        if s > kap:
                            kap, arg = s, name
                rows.append(dict(a=a, b=b, c=c, N=n0, kappa=kap, arg=arg, n_pert=n_valid,
                                 ch_a=ch["a"], ch_b=ch["b"], ch_c=ch["c"]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "study_b50.csv"), index=False)
    total = len(df)
    n0 = int((df.N == 0).sum())
    n2 = int((df.N >= 2).sum())
    kmax = df.kappa.max()
    top = df[df.kappa == kmax]
    stable = df[(df.kappa == 0) & (df.n_pert == 6)]
    df["any"] = df.ch_a | df.ch_b | df.ch_c
    with open(os.path.join(RES, "study_b50_summary.txt"), "w") as fh:
        fh.write(f"total {total}\nN0 {n0}\nN2 {n2}\nkmax {kmax}\nargmax {top.head(5).to_dict('records')}\n"
                 f"n_argmax {len(top)}\nstable_count {len(stable)}\nstable_examples {stable.head(5).to_dict('records')}\n"
                 f"maxN {df.N.max()} at {df.loc[df.N.idxmax()].to_dict()}\n"
                 f"frac_any {df['any'].mean()}\n")
    print(total, n0, n2, kmax, len(top), top.head(3).to_dict("records"), len(stable), stable.head(3).to_dict("records"))

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    vals = df.N.values
    bins = np.arange(0, vals.max() + 2) - 0.5
    ax.hist(vals, bins=bins, edgecolor="black", linewidth=0.4)
    ax.set_yscale("log")
    ax.set_xlabel("N(a, b, c)")
    ax.set_ylabel("число точек (лог. шкала)")
    ax.set_title(f"Распределение N по всем (a, b, c), 2 ≤ b ≤ 50 ({total} точек)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.savefig(os.path.join(FIG, "hist_N.pdf"))

    g = df.groupby("b")[["any", "ch_a", "ch_b", "ch_c"]].mean()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(g.index, g["any"], "k-o", ms=3, label="хотя бы одно из шести возмущений")
    ax.plot(g.index, g["ch_b"], "-", label="возмущение b ± 1")
    ax.plot(g.index, g["ch_a"], "-", label="возмущение a ± 1")
    ax.plot(g.index, g["ch_c"], "-", label="возмущение c ± 1")
    ax.set_xlabel("b")
    ax.set_ylabel("доля точек с ΔN ≠ 0")
    ax.set_title("Доля точек (a, c), у которых N меняется при возмущении")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIG, "frac_changed.pdf"))
    g.to_csv(os.path.join(RES, "frac_changed_by_b.csv"))
    return df


def sparse_check():
    bs = [2, 3, 10, 100, 499, 500, 501, 1000, 10**4, 10**5]
    pairs = [(2, 1), (3, 0), (7, 5)]
    rows = []
    for b in bs:
        for a, c in pairs:
            a1, c1 = a % b, c % b
            r = (count_sp_naive(a1, b, c1), count_sp_fastpow(a1, b, c1), count_sp_iter(a1, b, c1))
            rows.append(dict(b=b, a=a1, c=c1, naive=r[0], fastpow=r[1], iter=r[2], ok=r[0] == r[1] == r[2],
                             size_Y=len(sparse_set(b))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "sparse_check.csv"), index=False)
    assert df.ok.all()
    lines = [f"{r.b} & {r.size_Y} & {r.a} & {r.c} & {r.naive} & {r.fastpow} & {r.iter} \\\\" for r in df.itertuples()
             if (r.a, r.c) == (2 % r.b, 1 % r.b)]
    save_tex("sparse_check.tex", "\n".join(lines) + "\n")
    print(df)


def sparse_timing():
    bs = [10**3, 10**5, 10**7, 10**9, 10**12, 10**15]
    a, c = 2, 1
    model = {"naive": None, "fastpow": None, "iter": None}
    funcs = {"naive": count_sp_naive, "fastpow": count_sp_fastpow, "iter": count_sp_iter}

    def cost(name, b):
        ys = sparse_set(b)
        if name == "naive":
            return sum(ys)
        if name == "fastpow":
            return sum(mults_binpow(y) for y in ys)
        return b

    rows = []
    for b in bs:
        row = {"b": b}
        for name, fn in funcs.items():
            pred = None
            if model[name] is not None:
                pred = model[name] * cost(name, b)
            if pred is not None and pred > TIME_LIMIT:
                row[name] = None
                row[name + "_pred"] = pred
                row[name + "_N"] = None
            else:
                t, res = measure(fn, (a, b, c), repeats=1 if b >= 10**7 else 3)
                row[name] = t
                row[name + "_pred"] = pred
                row[name + "_N"] = res
                model[name] = t / cost(name, b)
        rows.append(row)
        print(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "sparse_timing.csv"), index=False)

    def cell(r, name):
        if r[name] is None or (isinstance(r[name], float) and np.isnan(r[name])):
            p = r[name + "_pred"]
            return f"не выполнять ($\\approx${human(p)})"
        return fmt_t(r[name])

    lines = [f"$10^{{{int(round(math.log10(r['b'])))}}}$ & {cell(r, 'naive')} & {cell(r, 'fastpow')} & {cell(r, 'iter')} \\\\"
             for r in rows]
    save_tex("sparse_timing.tex", "\n".join(lines) + "\n")
    return df


def human(sec):
    if sec < 3600:
        return f"{sec:.0f} с"
    if sec < 86400:
        return f"{sec / 3600:.1f} ч"
    if sec < 86400 * 365:
        return f"{sec / 86400:.0f} сут"
    y = sec / (86400 * 365)
    if y < 1e3:
        return f"{y:.0f} лет"
    e = int(math.floor(math.log10(y)))
    return f"$10^{{{e}}}$ лет"


def sparse_kappa():
    rows = []
    for b in (10**6, 10**9, 10**12):
        for a, c in ((2, 1), (3, 1), (2, 4), (7, 49), (b - 1, 1)):
            p = (a, b, c)
            n0 = count_sp_fastpow(*p)
            best, arg = 0.0, None
            detail = []
            for name, q in perturbations(*p):
                nq = count_sp_fastpow(*q)
                den = max(abs(qi - pi) / max(abs(pi), 1) for pi, qi in zip(p, q))
                s = abs(nq - n0) / max(n0, 1) / den
                detail.append(f"{name}:{nq}")
                if s > best:
                    best, arg = s, name
            rows.append(dict(b=b, a=a, c=c, Nsp=n0, kappa=best, arg=arg, detail=" ".join(detail)))
            print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "sparse_kappa.csv"), index=False)

    def fa(a, b):
        if a == b - 1:
            return "$b-1$"
        return str(a)

    lines = []
    for r in df.itertuples():
        lines.append(f"$10^{{{int(round(math.log10(r.b)))}}}$ & {fa(r.a, r.b)} & {r.c} & {r.Nsp} & "
                     f"{r.kappa:.3g} & {('$' + r.arg + '$') if isinstance(r.arg, str) else '--'} \\\\")
    save_tex("sparse_kappa.tex", "\n".join(lines) + "\n")
    return df


def sparse_c1():
    b = 10**12
    rng = random.Random(SEED)
    ys = sparse_set(b)
    sample = [rng.randrange(2, b - 1) for _ in range(1000)]
    ones = sum(count_sp_fastpow(a, b, 1) == 1 for a in sample)
    special = {}
    for a in (0, 1, 2, 3, 7, 10, b - 1):
        special[a] = count_sp_fastpow(a % b, b, 1)
    even = sum(1 for y in ys if y % 2 == 0)
    with open(os.path.join(RES, "sparse_c1.txt"), "w") as fh:
        fh.write(f"random_a {len(sample)} with N=1: {ones}\nspecial {special}\neven_y_in_Y {even}\n")
    print(ones, special, even)

    def a_label(a):
        if a == b - 1:
            return "$b-1$"
        if a == 5 ** 12 * 2 + 1:
            return "$2\\cdot 5^{12}+1$"
        return str(a)

    lines = [f"{a_label(a)} & {n} \\\\" for a, n in special.items()]
    save_tex("sparse_c1.tex", "\n".join(lines) + "\n")
    save_tex("sparse_c1_random.tex", f"{ones}")


if __name__ == "__main__":
    check_table()
    mult_counts()
    timing_full()
    task_tables()
    task_kappa10()
    task_zero_points()
    task_study50()
    sparse_check()
    sparse_kappa()
    sparse_c1()
    sparse_timing()

    # числа из замеров времени для текста отчёта -> report/tables/numbers.tex
    import report_numbers
    report_numbers.main()
    plt.show()
