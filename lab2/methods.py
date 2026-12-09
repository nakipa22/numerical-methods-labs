import math
from dataclasses import dataclass, field

RHO = (3 - math.sqrt(5)) / 2
GRID_LIMIT = 10**5


class Oracle:
    def __init__(self, f, budget=None):
        self.f = f
        self.budget = budget
        self.cache = {}
        self.nf = 0

    def __call__(self, x):
        if x in self.cache:
            return self.cache[x]
        v = self.f(x)
        self.cache[x] = v
        self.nf += 1
        return v

    def can(self, new_points):
        if self.budget is None:
            return True
        return self.nf + new_points + 1 <= self.budget

    def is_new(self, x):
        return x not in self.cache


@dataclass
class Result:
    method: str
    x: float
    fx: float
    a: float
    b: float
    iters: int
    nf: int
    reason: str
    history: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    nf_theory: int = None

    @property
    def L(self):
        return self.b - self.a


def finish(name, orc, a, b, k, reason, hist, x=None, steps=None):
    if x is None:
        x = (a + b) / 2
    fx = orc(x)
    return Result(name, x, fx, a, b, k, orc.nf, reason, hist, steps or [])


def grid_search(f, a, b, eps=None, budget=None, limit=GRID_LIMIT):
    orc = Oracle(f, budget)
    if budget is not None:
        n = budget - 2
    else:
        n = math.ceil((b - a) / eps)
    if n + 1 > limit:
        r = Result("grid", float("nan"), float("nan"), a, b, 0, 0, "превышен лимит")
        r.nf_theory = n + 1
        return r
    fa, fb = orc(a), orc(b)
    h = (b - a) / n
    xs = [a + i * h for i in range(n)] + [b]
    vals = [orc(x) for x in xs]
    i = min(range(n + 1), key=lambda j: (vals[j], j))
    lo = xs[max(i - 1, 0)]
    hi = xs[min(i + 1, n)]
    hist = [dict(k=0, a=a, b=b), dict(k=1, a=lo, b=hi)]
    reason = "бюджет" if budget is not None else "точность"
    return finish("grid", orc, lo, hi, 1, reason, hist)


def dichotomy(f, a, b, eps=None, delta=None, budget=None, max_iter=None):
    orc = Oracle(f, budget)
    orc(a), orc(b)
    if delta is None:
        delta = default_delta(eps)
    hist = [dict(k=0, a=a, b=b)]
    k = 0
    reason = None
    while True:
        if eps is not None and b - a <= 2 * eps:
            reason = "точность"
            break
        if max_iter is not None and k >= max_iter:
            reason = "число итераций"
            break
        if not orc.can(2):
            reason = "бюджет"
            break
        m = (a + b) / 2
        c, d = m - delta / 2, m + delta / 2
        if not (a < c < d < b):
            reason = "округление"
            break
        fc, fd = orc(c), orc(d)
        if fc <= fd:
            b = d
        else:
            a = c
        k += 1
        hist.append(dict(k=k, a=a, b=b, c=c, d=d, fc=fc, fd=fd))
    return finish("dichotomy", orc, a, b, k, reason, hist)


def golden(f, a, b, eps=None, budget=None, max_iter=None):
    orc = Oracle(f, budget)
    orc(a), orc(b)
    hist = [dict(k=0, a=a, b=b)]
    k = 0
    c = d = None
    reason = None
    while True:
        if eps is not None and b - a <= 2 * eps:
            reason = "точность"
            break
        if max_iter is not None and k >= max_iter:
            reason = "число итераций"
            break
        if c is None:
            c = a + RHO * (b - a)
            d = a + (1 - RHO) * (b - a)
        need = int(orc.is_new(c)) + int(orc.is_new(d))
        if not orc.can(need):
            reason = "бюджет"
            break
        if not (a < c < d < b):
            reason = "округление"
            break
        fc, fd = orc(c), orc(d)
        if fc <= fd:
            b = d
            k += 1
            hist.append(dict(k=k, a=a, b=b, c=c, d=d, fc=fc, fd=fd))
            d = c
            c = a + RHO * (b - a)
        else:
            a = c
            k += 1
            hist.append(dict(k=k, a=a, b=b, c=c, d=d, fc=fc, fd=fd))
            c = d
            d = a + (1 - RHO) * (b - a)
    return finish("golden", orc, a, b, k, reason, hist)


def fib_numbers(m):
    F = [1, 1]
    while len(F) <= m:
        F.append(F[-1] + F[-2])
    return F


def default_delta(eps):
    return eps / 10 if eps is not None else 1e-8


def fib_index(L0, eps, delta):
    F = [1, 1]
    while L0 / F[-1] + delta > 2 * eps:
        F.append(F[-1] + F[-2])
    return len(F) - 1


def fibonacci(f, a, b, eps=None, budget=None, M=None, delta=None):
    orc = Oracle(f, budget)
    orc(a), orc(b)
    if delta is None:
        delta = default_delta(eps)
    if M is None:
        if budget is not None:
            M = budget - 3
        else:
            M = fib_index(b - a, eps, delta)
    F = fib_numbers(M)
    hist = [dict(k=0, a=a, b=b)]
    k = 0
    reason = None
    c = a + F[M - 2] / F[M] * (b - a)
    d = a + F[M - 1] / F[M] * (b - a)
    m = M
    mid = None
    while m >= 3:
        need = int(orc.is_new(c)) + int(orc.is_new(d))
        if not orc.can(need):
            reason = "бюджет"
            break
        if not (a < c < d < b):
            reason = "округление"
            break
        fc, fd = orc(c), orc(d)
        if fc <= fd:
            b = d
            k += 1
            hist.append(dict(k=k, a=a, b=b, c=c, d=d, fc=fc, fd=fd, m=m))
            mid = c
            d = c
            c = a + F[m - 3] / F[m - 1] * (b - a)
        else:
            a = c
            k += 1
            hist.append(dict(k=k, a=a, b=b, c=c, d=d, fc=fc, fd=fd, m=m))
            mid = d
            c = d
            d = a + F[m - 2] / F[m - 1] * (b - a)
        m -= 1
    if reason is None and mid is not None:
        c2, d2 = mid, mid + delta
        if orc.can(int(orc.is_new(d2))) and a < c2 < d2 < b:
            fc, fd = orc(c2), orc(d2)
            if fc <= fd:
                b = d2
            else:
                a = c2
            k += 1
            hist.append(dict(k=k, a=a, b=b, c=c2, d=d2, fc=fc, fd=fd, m=2))
            reason = "точность" if eps is not None and b - a <= 2 * eps else "план выполнен"
        else:
            reason = "бюджет" if not orc.can(1) else "округление"
    if budget is not None and reason in ("план выполнен",):
        reason = "бюджет"
    return finish("fibonacci", orc, a, b, k, reason, hist)


def parabola_vertex(x1, f1, x2, f2, x3, f3):
    d12 = (f2 - f1) / (x2 - x1)
    d23 = (f3 - f2) / (x3 - x2)
    A = (d23 - d12) / (x3 - x1)
    if A <= 0:
        return None
    return (x1 + x2) / 2 - d12 / (2 * A)


def brent(f, a, b, eps, max_iter=500):
    orc = Oracle(f)
    orc(a), orc(b)
    tol1 = eps / 2
    tol2 = eps
    x = w = v = a + RHO * (b - a)
    fx = fw = fv = orc(x)
    e = 0.0
    step = 0.0
    hist = [dict(k=0, a=a, b=b, x=x)]
    steps = []
    k = 0
    reason = None
    while True:
        m = (a + b) / 2
        if abs(x - m) <= tol2 - (b - a) / 2:
            reason = "max(x-a, b-x) <= eps"
            break
        if k >= max_iter:
            reason = "число итераций"
            break
        kind = "golden"
        u = None
        if abs(e) > tol1 and len({x, w, v}) == 3:
            p = parabola_vertex(x, fx, w, fw, v, fv)
            if p is not None and a + tol1 <= p <= b - tol1 and abs(p - x) < abs(e) / 2:
                e = step
                step = p - x
                kind = "parabolic"
        if kind == "golden":
            e = (a - x) if x >= m else (b - x)
            step = RHO * e
        if abs(step) >= tol1:
            u = x + step
        else:
            u = x + (tol1 if b - x > x - a else -tol1)
        if not (a < u < b):
            reason = "округление"
            break
        fu = orc(u)
        if fu <= fx:
            if u >= x:
                a = x
            else:
                b = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
        k += 1
        steps.append(kind)
        hist.append(dict(k=k, a=a, b=b, x=x, u=u, kind=kind))
    return finish("brent", orc, a, b, k, reason, hist, x=x, steps=steps)
