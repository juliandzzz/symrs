"""Predefined one-letter Latin and Greek symbolic variables.

Import symbols directly for interactive REPL and notebook sessions without
calling `symbols` first. Like `sympy.abc`, this module is not star-imported
into top-level `symrs`, so names such as `E`, `I`, `M`, `N`, `Q`, `S`, `T`,
`pi`, `gamma`, and `zeta` do not shadow top-level constructors or constants.

Because ``lambda`` is a Python keyword, the lowercase Greek letter is
exported as ``lamda`` (matching `sympy.abc`).

Examples
--------
>>> from symrs.abc import x, y, alpha
>>> import symrs as sr
>>> sr.expand((x + y) ** 2) == x**2 + 2 * x * y + y**2
True
>>> sr.diff(alpha * x**2, x) == 2 * alpha * x
True
"""

from __future__ import annotations

from .core import Symbol

greeks: tuple[str, ...] = (
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "iota",
    "kappa",
    "lamda",
    "mu",
    "nu",
    "xi",
    "omicron",
    "pi",
    "rho",
    "sigma",
    "tau",
    "upsilon",
    "phi",
    "chi",
    "psi",
    "omega",
)

a: Symbol = Symbol("a")
b: Symbol = Symbol("b")
c: Symbol = Symbol("c")
d: Symbol = Symbol("d")
e: Symbol = Symbol("e")
f: Symbol = Symbol("f")
g: Symbol = Symbol("g")
h: Symbol = Symbol("h")
i: Symbol = Symbol("i")
j: Symbol = Symbol("j")
k: Symbol = Symbol("k")
l: Symbol = Symbol("l")  # noqa: E741
m: Symbol = Symbol("m")
n: Symbol = Symbol("n")
o: Symbol = Symbol("o")
p: Symbol = Symbol("p")
q: Symbol = Symbol("q")
r: Symbol = Symbol("r")
s: Symbol = Symbol("s")
t: Symbol = Symbol("t")
u: Symbol = Symbol("u")
v: Symbol = Symbol("v")
w: Symbol = Symbol("w")
x: Symbol = Symbol("x")
y: Symbol = Symbol("y")
z: Symbol = Symbol("z")
A: Symbol = Symbol("A")
B: Symbol = Symbol("B")
C: Symbol = Symbol("C")
D: Symbol = Symbol("D")
E: Symbol = Symbol("E")
F: Symbol = Symbol("F")
G: Symbol = Symbol("G")
H: Symbol = Symbol("H")
I: Symbol = Symbol("I")  # noqa: E741
J: Symbol = Symbol("J")
K: Symbol = Symbol("K")
L: Symbol = Symbol("L")
M: Symbol = Symbol("M")
N: Symbol = Symbol("N")
O: Symbol = Symbol("O")  # noqa: E741
P: Symbol = Symbol("P")
Q: Symbol = Symbol("Q")
R: Symbol = Symbol("R")
S: Symbol = Symbol("S")
T: Symbol = Symbol("T")
U: Symbol = Symbol("U")
V: Symbol = Symbol("V")
W: Symbol = Symbol("W")
X: Symbol = Symbol("X")
Y: Symbol = Symbol("Y")
Z: Symbol = Symbol("Z")
alpha: Symbol = Symbol("alpha")
beta: Symbol = Symbol("beta")
gamma: Symbol = Symbol("gamma")
delta: Symbol = Symbol("delta")
epsilon: Symbol = Symbol("epsilon")
zeta: Symbol = Symbol("zeta")
eta: Symbol = Symbol("eta")
theta: Symbol = Symbol("theta")
iota: Symbol = Symbol("iota")
kappa: Symbol = Symbol("kappa")
lamda: Symbol = Symbol("lamda")
mu: Symbol = Symbol("mu")
nu: Symbol = Symbol("nu")
xi: Symbol = Symbol("xi")
omicron: Symbol = Symbol("omicron")
pi: Symbol = Symbol("pi")
rho: Symbol = Symbol("rho")
sigma: Symbol = Symbol("sigma")
tau: Symbol = Symbol("tau")
upsilon: Symbol = Symbol("upsilon")
phi: Symbol = Symbol("phi")
chi: Symbol = Symbol("chi")
psi: Symbol = Symbol("psi")
omega: Symbol = Symbol("omega")
Gamma: Symbol = Symbol("Gamma")
Delta: Symbol = Symbol("Delta")
Theta: Symbol = Symbol("Theta")
Lambda: Symbol = Symbol("Lambda")
Xi: Symbol = Symbol("Xi")
Pi: Symbol = Symbol("Pi")
Sigma: Symbol = Symbol("Sigma")
Upsilon: Symbol = Symbol("Upsilon")
Phi: Symbol = Symbol("Phi")
Psi: Symbol = Symbol("Psi")
Omega: Symbol = Symbol("Omega")

__all__ = [
    "A",
    "B",
    "C",
    "D",
    "Delta",
    "E",
    "F",
    "G",
    "Gamma",
    "H",
    "I",
    "J",
    "K",
    "L",
    "Lambda",
    "M",
    "N",
    "O",
    "Omega",
    "P",
    "Phi",
    "Pi",
    "Psi",
    "Q",
    "R",
    "S",
    "Sigma",
    "T",
    "Theta",
    "U",
    "Upsilon",
    "V",
    "W",
    "X",
    "Xi",
    "Y",
    "Z",
    "a",
    "alpha",
    "b",
    "beta",
    "c",
    "chi",
    "d",
    "delta",
    "e",
    "epsilon",
    "eta",
    "f",
    "g",
    "gamma",
    "greeks",
    "h",
    "i",
    "iota",
    "j",
    "k",
    "kappa",
    "l",
    "lamda",
    "m",
    "mu",
    "n",
    "nu",
    "o",
    "omega",
    "omicron",
    "p",
    "phi",
    "pi",
    "psi",
    "q",
    "r",
    "rho",
    "s",
    "sigma",
    "t",
    "tau",
    "theta",
    "u",
    "upsilon",
    "v",
    "w",
    "x",
    "xi",
    "y",
    "z",
    "zeta",
]
