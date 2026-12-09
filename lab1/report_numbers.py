"""Числа из замеров времени для текста отчёта.

Читает results/timing_full.csv и results/sparse_timing.csv и пишет
report/tables/numbers.tex с командами \\slopeNaiveBig, \\ratioNaiveIter и т.п.,
которые report.tex подставляет в текст. Запускается в конце experiments.py,
можно и отдельно: python report_numbers.py

Если структура замеров у вас получилась другой (например, какой-то замер
выполнился или, наоборот, был пропущен), скрипт напечатает предупреждение:
тогда соответствующую фразу в report.tex нужно переписать вручную.
"""
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
TAB = os.path.join(ROOT, "report", "tables")


def round_sig(x, sig=2):
    """4601.6 -> 4600, 12345 -> 12000."""
    if x == 0:
        return 0
    d = sig - int(math.floor(math.log10(abs(x)))) - 1
    return int(round(x, d)) if d <= 0 else round(x, d)


def fmt_num(x):
    s = f"{x:.10g}"
    return s


def minutes_phrase(seconds):
    m = max(1, int(round(seconds / 60)))
    word = "минуты" if (m % 10 == 1 and m % 100 != 11) else "минут"
    return f"{m}~{word}"


def human(sec):
    """Длительность словами для текста: 40 с, 66 мин, 1.1 ч, 46 сут, 130 лет."""
    if sec < 120:
        return f"{sec:.0f}~с"
    if sec < 2 * 3600:
        return f"{sec / 60:.0f}~мин"
    if sec < 2 * 86400:
        return f"{sec / 3600:.1f}~ч"
    if sec < 2 * 365 * 86400:
        return f"{sec / 86400:.0f}~сут"
    return f"{sec / (365 * 86400):.0f}~лет"


def isnan(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def main():
    warnings = []
    df = pd.read_csv(os.path.join(RES, "timing_full.csv"))
    lb = np.log10(df["b"].values)
    slopes = {}
    for col in ("naive", "fastpow", "iter"):
        lt = np.log10(df[col].values)
        slopes[col] = (np.polyfit(lb, lt, 1)[0], np.polyfit(lb[2:], lt[2:], 1)[0])

    last = df.iloc[-1]
    ratio = last["naive"] / last["iter"]
    t_naive = last["naive"]
    t_naive_2 = round(t_naive, 2)
    t_extr = t_naive_2 * 100

    sp = pd.read_csv(os.path.join(RES, "sparse_timing.csv")).set_index("b")

    def get(b, col):
        v = sp.loc[b, col] if b in sp.index else None
        return None if isnan(v) else float(v)

    naive_pred_1e7 = get(10**7, "naive_pred")
    iter_pred_1e9 = get(10**9, "iter_pred")
    iter_t_1e9 = get(10**9, "iter")
    fast_t_1e15 = get(10**15, "fastpow")

    naive_t_1e7 = get(10**7, "naive")
    naive_pred_1e9 = get(10**9, "naive_pred")
    iter_pred_1e12 = get(10**12, "iter_pred")

    # naive на разреженной модели: при 10^7 либо только оценка, либо реальный замер
    if naive_t_1e7 is None:
        sp_naive_text = (f"naive делает около $250b$ умножений, уже при $10^7$ оценка "
                         f"{human(naive_pred_1e7)}, поэтому замер не делался.")
    else:
        sp_naive_text = (f"naive делает около $250b$ умножений: при $10^7$ оценка была {human(naive_pred_1e7)}, "
                         f"замер выполнен ({human(naive_t_1e7)}), а при $10^9$ оценка уже {human(naive_pred_1e9)}.")

    # iter на разреженной модели: при 10^9 либо замер, либо только оценка
    if iter_t_1e9 is not None:
        sp_iter_text = (f"iter делает $b$ умножений, при $10^9$ оценка была {human(iter_pred_1e9)}, "
                        f"замер выполнен ({human(iter_t_1e9)}), а при $10^{{12}}$ оценка уже {human(iter_pred_1e12)}.")
    else:
        sp_iter_text = (f"iter делает $b$ умножений, уже при $10^9$ оценка {human(iter_pred_1e9)}, "
                        f"поэтому замер не делался.")

    # наклоны: проверка, что они похожи на теорию
    sn, sf, si = slopes["naive"][1], slopes["fastpow"][1], slopes["iter"][1]
    if not 1.8 <= sn <= 2.2:
        warnings.append(f"наклон naive = {sn:.2f}, ожидалось около 2. Замеры, похоже, неустойчивы — перезапустите experiments.py.")
    if not 0.85 <= si <= 1.2:
        warnings.append(f"наклон iter = {si:.2f}, ожидалось около 1. Замеры, похоже, неустойчивы — перезапустите experiments.py.")
    if sf > 1:
        fast_slope_text = "У fastpow наклон немного больше 1, потому что сложность $b\\log b$, а не просто $b$."
    else:
        fast_slope_text = ("У fastpow наклон по замерам не больше 1, хотя для $b\\log b$ он должен быть немного больше 1: "
                           "один вызов длится доли миллисекунды, и замер чувствителен к посторонним затратам.")
        warnings.append(f"наклон fastpow = {sf:.2f} не больше 1 — в отчёт подставлена осторожная фраза; "
                        "лучше перезапустить experiments.py.")

    def opt(x, f):
        return f(x) if x is not None else "??"

    macros = {
        "slopeNaiveAll": f"{slopes['naive'][0]:.2f}",
        "slopeFastAll": f"{slopes['fastpow'][0]:.2f}",
        "slopeIterAll": f"{slopes['iter'][0]:.2f}",
        "slopeNaiveBig": f"{slopes['naive'][1]:.2f}",
        "slopeFastBig": f"{slopes['fastpow'][1]:.2f}",
        "slopeIterBig": f"{slopes['iter'][1]:.2f}",
        "ratioNaiveIter": fmt_num(round_sig(ratio, 2)),
        "tNaiveTenFour": f"{t_naive_2:.2f}",
        "tNaiveExtr": f"{t_extr:.0f}",
        "tNaiveExtrMin": minutes_phrase(t_extr) if t_extr >= 120 else f"{t_extr:.0f}~с",
        "spNaivePredSeven": opt(naive_pred_1e7, lambda x: f"{x:.0f}"),
        "spIterPredNine": opt(iter_pred_1e9, lambda x: f"{x:.0f}"),
        "spIterNine": opt(iter_t_1e9, lambda x: f"{x:.0f}"),
        "spFastFifteenMs": opt(fast_t_1e15, lambda x: fmt_num(round_sig(x * 1000, 2))),
        "spNaiveText": sp_naive_text,
        "spIterText": sp_iter_text,
        "fastSlopeText": fast_slope_text,
    }

    os.makedirs(TAB, exist_ok=True)
    lines = ["% Сгенерировано report_numbers.py из results/*.csv — не править вручную."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    with open(os.path.join(TAB, "numbers.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print("Числа для отчёта (report/tables/numbers.tex):")
    for k, v in macros.items():
        print(f"  {k:18s} = {v.replace('~', ' ')}")
    for w in warnings:
        print("ВНИМАНИЕ:", w)


if __name__ == "__main__":
    main()
