"""Small arithmetic fixtures. Binary64 model, independent rational references.
Run with python3 cases.py (assertions enabled). No external dependencies.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import copysign, inf, isfinite, nextafter, sqrt
from random import Random


class Unavailable(Exception):
    pass


def outward(f, direction, exact_zero=False):
    if exact_zero:
        return 0.0
    z = nextafter(f, direction)
    if not isfinite(f) or not isfinite(z):
        raise Unavailable("range")
    # Preserve monotonicity at zero when using the exact-zero shortcut.
    if f == 0 and copysign(1, f) != copysign(1, direction):
        return 0.0
    return z


@dataclass(frozen=True)
class B:
    l: float
    h: float

    def __neg__(self):
        return B(-self.h, -self.l)

    def __add__(self, other):
        return B(outward(self.l + other.l, -inf, self.l == -other.l),
                 outward(self.h + other.h, inf, self.h == -other.h))

    def __sub__(self, other):
        return self + -other

    def __mul__(self, other):
        corners = [(a*b, a == 0 or b == 0) for a in (self.l, self.h)
                   for b in (other.l, other.h)]
        return B(min(outward(z, -inf, exact) for z, exact in corners),
                 max(outward(z, inf, exact) for z, exact in corners))

    def __truediv__(self, other):
        if other.l <= 0:
            raise Unavailable("denominator")
        return self * B(outward(1/other.h, -inf), outward(1/other.l, inf))

    def root(self):
        if self.l < 0:
            raise Unavailable("sqrt")
        return B(outward(sqrt(self.l), -inf, self.l == 0),
                 outward(sqrt(self.h), inf, self.h == 0))


def pt(x):
    return B(float(x), float(x))


def le(a, b, yes, no):
    if a.h <= b.l:
        return yes()
    if b.h < a.l:
        return no()
    x, y = yes(), no()
    return B(min(x.l, y.l), max(x.h, y.h))


def eq(a, b, yes, no):
    return le(a, b, lambda: le(b, a, yes, no), no)


def width(m, box):
    return max(outward(m-box.l, inf, m == box.l),
               outward(box.h-m, inf, m == box.h))


Z, O, T = map(pt, (0, 1, 2))
CUT = 1e-7


def report(name, m, ref, box, path):
    a = width(m, box)
    err = abs(Q(m)-ref)
    assert Q(box.l) <= ref <= Q(box.h)
    assert err <= Q(a)
    ratio = f"{float(Q(a)/err):.5g}" if err else "exact"
    print(f"{name:20} {path:17} {m:.16g} {float(err):.6g} {a:.6g} {ratio}")


def seq(name, a, b, x, y, shared=True, duplicate=False, mismatch=False):
    # Unit sensitivity. One shared source, two distinct sources or same residual ID.
    vx, vy = a*a, b*b
    c = a*b if shared else 0.0
    scale = max(vx, vy)
    v, s = vy/scale, c/scale
    d = vx/scale + v - 2*s
    if d <= CUT:
        sd = sqrt(scale)
        delta = (b-a)/sd
        den = delta*delta
        assert shared
        w = (b/sd)*delta/den if den else 0.5
        path = "diff" if den else "tie"
    elif vx == c:
        w, path = 1.0, "endpoint"
    else:
        w, path = (v-s)/d, "direct"
    m = w*x + (1-w)*y

    A, B0 = Q(a), Q(b)
    C = A*B0 if shared else Q(0)
    D = A*A + B0*B0 - 2*C
    direct = D > Q(CUT)*max(A*A, B0*B0)
    target = "direct" if direct else ("diff" if D else "tie")
    assert ((path == "direct") != direct) == mismatch
    W = (B0*B0-C)/D if D else Q(1, 2)
    ref = W*Q(x) + (1-W)*Q(y)

    aa, bb = pt(a), pt(b)
    vx, vy = aa*aa, bb*bb
    if duplicate:
        c = Z + (Z + O*O*pt(1))
    else:
        c = (Z + aa*bb) + Z if shared else Z
    scale = le(vx, vy, lambda: vy, lambda: vx)
    v, s = vy/scale, c/scale
    d = vx/scale + v - T*s

    def difference():
        delta = (bb-aa)/scale.root()
        den = (Z + delta*delta) + Z
        num = (Z + bb/scale.root()*delta) + Z

        def tie():
            left, right = ([O], [O]) if duplicate else ([O, Z], [Z, O])
            diffs = [p-q for p, q in zip(left, right)]
            numer = sum((-(q*t) for q, t in zip(right, diffs)), Z)
            denom = sum((t*t for t in diffs), Z)
            return eq(denom, Z, lambda: pt(.5), lambda: numer/denom)

        return eq(den, Z, tie, lambda: num/den)

    w = le(d, pt(CUT), difference, lambda: eq(vx, c, lambda: O, lambda: (v-s)/d))
    report(name, m, ref, w*pt(x)+(O-w)*pt(y), path+"/"+target)


def correction(a, b, c, x, y, z, name):
    vx, vy, vc = a*a, b*b, c*c
    if not vx or not vy:
        m = x if not vx else y
        ref = Q(m)
    else:
        s = min(vx, vy, vc)
        i, j, k = s/vx, s/vy, s/vc
        d = i+j-k
        m = i/d*x + j/d*y + (-k/d)*z
        i, j, k = (1/Q(t)**2 for t in (a, b, c))
        ref = (i*Q(x)+j*Q(y)-k*Q(z))/(i+j-k)

    vx, vy, vc = [pt(t)*pt(t) for t in (a, b, c)]

    def formula():
        def low(p, q):
            return le(p, q, lambda: p, lambda: q)

        s = low(vc, low(vx, vy))
        i, j, k = s/vx, s/vy, s/vc
        d = i+j-k
        return i/d*pt(x) + j/d*pt(y) + -(k/d)*pt(z)

    box = eq(vx, Z, lambda: pt(x), lambda: eq(vy, Z, lambda: pt(y), formula))
    report(name, m, ref, box, "correction")


def joint(name, a, b, c, x, y):
    # Two positive marginals, positive definite. c = product of two source
    # amplitudes 1 and c. At most one rotation, positive eigen projection.
    u, v = sqrt(a*a), sqrt(b*b)
    off = c/u/v
    p, r = a*a/u/u, b*b/v/v
    co, sn = 1.0, 0.0
    if off > 2.3e-16:
        tau = (r-p)/(2*off)
        t = (-1.0 if tau < 0 else 1.0)/(abs(tau)+sqrt(1+tau*tau))
        co = 1/sqrt(1+t*t)
        sn = t*co
        p, r = p-t*off, r+t*off
    assert min(p, r) > 0

    def mean(u, v, small, co, sn, p, r, x, y):
        a, b = small/u, small/v
        start = Z if isinstance(a, B) else 0.0
        P, R = start + co*a + (-sn)*b, start + sn*a + co*b
        i, j = P/p, R/r
        total = start + i*P + j*R
        w = (start + i*co*a + j*sn*a)/total
        z = (start + i*(-sn)*b + j*co*b)/total
        return start + w*x + z*y

    m = mean(u, v, min(u, v), co, sn, p, r, x, y)
    # With c=0 or exact rotation of [[1,h],[h,1]], the real result equals GLS.
    A, B0, C = Q(a)**2, Q(b)**2, Q(c)
    assert A*B0 > C*C and (C == 0 or C > Q(2.3e-16)*Q(a)*Q(b))
    ref = ((B0-C)*Q(x)+(A-C)*Q(y))/(A+B0-2*C)
    u, v = (pt(t)*pt(t) for t in (a, b))
    u, v = u.root(), v.root()
    h = ((Z + O*pt(c)) + Z)/v/u
    small = le(u, v, lambda: u, lambda: v)
    if h.h <= 2.3e-16:
        co, sn, p, r = O, Z, O, O
    else:
        assert h.l > 2.3e-16
        tau = (O-O)/(T*h)
        t = O/(tau+(O+tau*tau).root())
        co = O/(O+t*t).root()
        sn = t*co
        p, r = O-t*h, O+t*h
    box = mean(u, v, small, co, sn, p, r, pt(x), pt(y))
    report(name, m, ref, box, "joint2")


def refuse(name, f):
    try:
        f()
    except Unavailable as exc:
        print(name, "NOT ESTABLISHED", exc)
        return
    raise AssertionError(name)


def endpoint():
    # x has unit shared amplitude, y adds independent variance 3.
    vx, vy, c = O*O, T*T, (Z + O*O) + Z
    v, s = vy/vy, c/vy
    d = vx/vy + v - T*s
    assert d.l > CUT
    w = eq(vx, c, lambda: O, lambda: (v-s)/d)
    report("endpoint", 7.0, Q(7), w*pt(7)+(O-w)*pt(3), "vx=c")


def nested():
    # Stored child means and a signed parent weight. Unamplified addition fails.
    left, right = Q(1)+Q(1, 2**54), Q(1)-Q(1, 2**54)
    w = Q(2**24)
    target = w*left+(1-w)*right
    m = 1.0
    a = 0.0
    for k in [1-w, w]:
        a = outward(a + outward(abs(float(k))*2**-54, inf), inf)
    assert Q(2, 2**54) < abs(Q(m)-target) <= Q(a)
    print("nested signed weights", "error", float(abs(Q(m)-target)), "width", a)


def main():
    print("case path(float/real) mean abs_error width width/error")
    endpoint()
    seq("direct", 1.0, 2.0, 1.0, 3.0, False)
    seq("large-w", 1.0, 1.0+3*2**-52, 1.0, 3.0)
    seq("near-proportional", 1.0, 1.00000003, -4.0, 7.0)
    seq("switch", 1.0, float.fromhex("0x1.0014bb198bb45p+0"), 1.0, 3.0,
        mismatch=True)
    seq("tie-distinct", 1.0, 1.0, 1.0, 3.0)
    seq("tie-duplicate", 1.0, 1.0, 2.0, 2.0, duplicate=True)
    correction(.75, .8, 1.0, 2.0, 5.0, 4.0, "correction")
    correction(0.0, .8, 1.0, 2.0, 5.0, 4.0, "zero variance")
    joint("diagonal", 1.0, 2.0, 0.0, 1.0, 3.0)
    joint("rotated", 1.0, 2.0, .5, 1.0, 3.0)
    joint("ill-conditioned", 1.0, 1.0, 1-2**-36, 1.0, 3.0)
    refuse("near singular", lambda: joint("singular-limit", 1.0, 1.0,
                                          1-2**-52, 1.0, 3.0))
    refuse("overflow", lambda: pt(1e308)*pt(2))
    tiny = nextafter(0, inf)
    assert (pt(tiny)*pt(.5)).h == tiny
    refuse("underflow", lambda: O/(pt(tiny)*pt(.5)))
    nested()
    rng = Random(34)
    for _ in range(1000):
        a, b, m = (rng.uniform(-100, 100) for _ in range(3))
        v = (pt(a)+pt(b))*pt(a)/pt(abs(b))
        ref = (Q(a)+Q(b))*Q(a)/abs(Q(b))
        assert Q(v.l) <= ref <= Q(v.h) and abs(Q(m)-ref) <= Q(width(m, v))
    print("1000 exact rational arithmetic checks passed")


if __name__ == "__main__":
    main()
