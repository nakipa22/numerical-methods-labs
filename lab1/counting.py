def count_naive(a: int, b: int, c: int) -> int:
    n = 0
    for y in range(b):
        r = 1 % b
        for _ in range(y):
            r = r * a % b
        if r == c:
            n += 1
    return n


def binpow(a: int, y: int, b: int) -> int:
    r = 1 % b
    a %= b
    while y > 0:
        if y & 1:
            r = r * a % b
        a = a * a % b
        y >>= 1
    return r


def count_fastpow(a: int, b: int, c: int) -> int:
    n = 0
    for y in range(b):
        if pow(a, y, b) == c:
            n += 1
    return n


def count_iter(a: int, b: int, c: int) -> int:
    n = 0
    r = 1 % b
    for y in range(b):
        if r == c:
            n += 1
        r = r * a % b
    return n


def sparse_set(b: int, k: int = 500) -> list:
    return sorted({i * (b - 1) // (k - 1) for i in range(k)})


def count_sp_naive(a: int, b: int, c: int, k: int = 500) -> int:
    n = 0
    for y in sparse_set(b, k):
        r = 1 % b
        for _ in range(y):
            r = r * a % b
        if r == c:
            n += 1
    return n


def count_sp_fastpow(a: int, b: int, c: int, k: int = 500) -> int:
    n = 0
    for y in sparse_set(b, k):
        if pow(a, y, b) == c:
            n += 1
    return n


def count_sp_iter(a: int, b: int, c: int, k: int = 500) -> int:
    ys = set(sparse_set(b, k))
    n = 0
    r = 1 % b
    for y in range(b):
        if r == c and y in ys:
            n += 1
        r = r * a % b
    return n


def mults_naive(b: int) -> int:
    return b * (b - 1) // 2


def mults_binpow(y: int) -> int:
    if y == 0:
        return 0
    return y.bit_length() + bin(y).count("1")


def mults_fastpow(b: int) -> int:
    return sum(mults_binpow(y) for y in range(b))


def mults_iter(b: int) -> int:
    return b


def perturbations(a: int, b: int, c: int):
    res = []
    for s in (-1, 1):
        res.append(("a" + ("-1" if s < 0 else "+1"), ((a + s) % b, b, c)))
    for s in (-1, 1):
        res.append(("c" + ("-1" if s < 0 else "+1"), (a, b, (c + s) % b)))
    for s in (-1, 1):
        b2 = b + s
        if b2 >= 2:
            res.append(("b" + ("-1" if s < 0 else "+1"), (a % b2, b2, c % b2)))
    return res


def sensitivity(p, q, count) -> float:
    n_p = count(*p)
    n_q = count(*q)
    den = max(abs(qi - pi) / max(abs(pi), 1) for pi, qi in zip(p, q))
    if den == 0:
        return None
    return abs(n_q - n_p) / max(n_p, 1) / den


def kappa_lab(a: int, b: int, c: int, count=count_iter):
    best = 0.0
    arg = None
    for name, q in perturbations(a, b, c):
        s = sensitivity((a, b, c), q, count)
        if s is not None and s > best:
            best = s
            arg = name
    return best, arg
