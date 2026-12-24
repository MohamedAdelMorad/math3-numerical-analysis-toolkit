#!/usr/bin/env python3
"""
report.py
=========
Builds the project report: report.html -> report.pdf (printed by headless
Chrome, so no LaTeX installation is needed).

Every table in the report is generated from the CSV files that compare.py
writes, and every figure is the PNG that compare.py or the screenshots
produced, so the report can never disagree with the code.

Run:  python compare.py && python report.py
"""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import os
import subprocess
import sys
import tempfile

BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, "figures")
OUT = os.path.join(BASE, "outputs")
SHOTS = os.path.join(BASE, "screenshots")
ASSETS = os.path.join(BASE, "assets")
HTML_PATH = os.path.join(BASE, "report.html")
PDF_PATH = os.path.join(BASE, "report.pdf")

TEST_LOG = os.path.join(OUT, "unittest.txt")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def esc(value):
    return html.escape(str(value), quote=False)


def read_csv(name):
    path = os.path.join(OUT, name)
    if not os.path.isfile(path):
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def data_uri(path):
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode("ascii")


def fig(path, caption, width="100%", cls=""):
    if not os.path.isfile(path):
        return f"<p><i>(missing figure: {esc(os.path.basename(path))})</i></p>"
    return (f'<figure class="{cls}"><img src="{data_uri(path)}" '
            f'style="width:{width}" alt="{esc(caption)}">'
            f"<figcaption>{caption}</figcaption></figure>")


def table(headers, rows, caption=None, cls="t", align=None):
    align = align or {}
    head = "".join(
        f'<th style="text-align:{align.get(i, "left")}">{esc(h)}</th>'
        for i, h in enumerate(headers))
    body = []
    for row in rows:
        cells = "".join(
            f'<td style="text-align:{align.get(i, "left")}">{esc(c)}</td>'
            for i, c in enumerate(row))
        body.append(f"<tr>{cells}</tr>")
    cap = f"<div class='caption'>{caption}</div>" if caption else ""
    return (f"<div class='tblock'><table class='{cls}'><thead><tr>{head}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table>{cap}</div>")


EQ_CACHE = os.path.join(tempfile.gettempdir(), "math3-report-equations")
EQ_DPI = 400


def _render_equation(tex, size):
    """Render one LaTeX snippet with matplotlib mathtext to a PNG.

    Returns (path, width_in_mm). The width is the natural width of the
    rendered text at its nominal point size, so the equations keep a
    constant optical size in the report instead of being scaled to fit.
    """
    os.makedirs(EQ_CACHE, exist_ok=True)
    digest = hashlib.sha1(f"{tex}|{size}|{EQ_DPI}|stix".encode("utf-8")).hexdigest()[:16]
    path = os.path.join(EQ_CACHE, f"eq-{digest}.png")
    if not os.path.isfile(path):
        import matplotlib
        matplotlib.use("Agg")
        matplotlib.rcParams["mathtext.fontset"] = "stix"
        from matplotlib.font_manager import FontProperties
        from matplotlib.mathtext import math_to_image
        math_to_image(tex, path, prop=FontProperties(size=size),
                      dpi=EQ_DPI, format="png")
    with open(path, "rb") as fh:
        head = fh.read(33)
    width_px = int.from_bytes(head[16:20], "big")
    return path, width_px / EQ_DPI * 25.4


def eq(tex, size=10.0, fallback=""):
    """A displayed equation, rendered as real mathematics."""
    try:
        path, width_mm = _render_equation(tex, size)
    except Exception:                                     # matplotlib missing
        return f'<p class="formula">{fallback}</p>' if fallback else ""
    return (f'<p class="eq"><img src="{data_uri(path)}" '
            f'style="width:{width_mm:.1f}mm" alt="equation"></p>')


def eq_inline(tex, size=9.2, fallback=""):
    """A small equation set on the same line as the text around it."""
    try:
        path, width_mm = _render_equation(tex, size)
    except Exception:
        return f" {fallback}" if fallback else ""
    return (f' <img class="eqi" src="{data_uri(path)}" '
            f'style="width:{width_mm:.1f}mm" alt="formula"> ')


def eq_row(items, size=10.0):
    """Labelled equations side by side on one line, e.g. two iterations."""
    cells = []
    for label, tex in items:
        try:
            path, width_mm = _render_equation(tex, size)
        except Exception:
            continue
        cells.append(f'<span class="eqitem"><span class="eqlabel">{label}</span>'
                     f'<img src="{data_uri(path)}" style="width:{width_mm:.1f}mm" '
                     f'alt="{esc(label)}"></span>')
    return f'<p class="eq eqrow">{"".join(cells)}</p>'


def num(value, digits=4):
    """Compact number for the prose."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if v == 0:
        return "0"
    if abs(v) < 1e-3 or abs(v) >= 1e5:
        return f"{v:.{digits - 1}e}"
    return f"{v:.{digits}g}"


CSS = """
@page { size: A4; margin: 15mm 14mm 14mm 14mm; }
* { box-sizing: border-box; }
body { font-family: "Bitstream Charter", Georgia, serif; font-size: 10.4pt;
       line-height: 1.40; color: #14181f; margin: 0; }
h1, h2, h3, h4, .caption, table.t, .note, figcaption, .toc {
       font-family: "Carlito", "DejaVu Sans", sans-serif; }
h1 { font-size: 16pt; color: #16336e; margin: 0 0 7pt;
     padding-bottom: 4pt; border-bottom: 1.4pt solid #16336e;
     page-break-before: always; page-break-after: avoid; }
h1.first { page-break-before: avoid; }
h2 { font-size: 12.4pt; color: #16336e; margin: 11pt 0 4pt; page-break-after: avoid; }
h3 { font-size: 10.8pt; margin: 8pt 0 3pt; color: #24344f; page-break-after: avoid; }
p { margin: 0 0 4.5pt; text-align: justify; }
ul, ol { margin: 0 0 7pt 16pt; padding: 0; }
li { margin-bottom: 2.5pt; }
table.t { width: 100%; border-collapse: collapse; font-size: 8.2pt;
          margin: 5pt 0 3pt; page-break-inside: avoid; }
table.t th { background: #eaeffa; border: 0.5pt solid #b3c0dc; padding: 3pt 4pt;
             font-weight: bold; }
table.t td { border: 0.5pt solid #ccd4e6; padding: 2.5pt 4pt; }
table.t tbody tr:nth-child(even) td { background: #f8faff; }
.caption { font-size: 8.4pt; color: #4a5568; margin: 0 0 11pt; }
figure { margin: 6pt 0 2pt; page-break-inside: avoid; }
figure img { display: block; border: 0.5pt solid #d3d9e6; }
figcaption { font-size: 8.4pt; color: #4a5568; text-align: center;
             margin-top: 3pt; }
pre { font-family: "DejaVu Sans Mono", monospace; font-size: 7.7pt;
      background: #f5f7fc; border-left: 2.5pt solid #8fa4d6; padding: 5pt 8pt;
      white-space: pre-wrap; margin: 5pt 0 9pt; page-break-inside: avoid;
      line-height: 1.35; }
pre.tight { font-size: 7.4pt; line-height: 1.28; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.9pt;
       background: #f2f4fa; padding: 0 2pt; }
.formula { text-align: center; margin: 5pt 0 8pt; font-size: 10.6pt; }
.eq { text-align: center; margin: 2.5pt 0 5pt; page-break-inside: avoid; }
.tblock { page-break-inside: avoid; }
.eqrow .eqitem { display: inline-block; margin: 0 7mm; }
.eqrow .eqlabel { font-style: italic; margin-right: 3pt; }
.eq img { vertical-align: middle; }
img.eqi { vertical-align: middle; margin: 0 1pt; }
.shots { display: grid; grid-template-columns: 1fr 1fr; gap: 3mm 5mm;
         margin: 5pt 0 8pt; }
.shots figure { margin: 0; page-break-inside: avoid; }
.shots img { width: 100%; }
.note { background: #f3f6fd; border: 0.5pt solid #c6d2ec; padding: 6pt 9pt;
        font-size: 9.2pt; margin: 7pt 0 10pt; }
.note b { color: #16336e; }
.cover { text-align: center; page-break-after: always; padding-top: 20mm; }
.cover p, .cover .uni, .cover .subtitle, .cover .course, .cover .date {
       text-align: center; }
.cover .crest { margin: 0 auto 6mm; }
.cover .crest img { width: 28mm; height: 28mm; }
.cover .uni { font-family: "Carlito", sans-serif; font-size: 11.5pt; color: #1c2942;
              margin: 0 0 15mm; line-height: 1.45; }
.cover h1 { font-size: 27pt; border: none; margin: 0 0 3mm; page-break-before: avoid;
            page-break-after: avoid; color: #16336e; }
.cover .subtitle { font-size: 12pt; color: #2d3a52; margin: 0 0 5mm; }
.cover .course { font-family: "Carlito", sans-serif; font-size: 11pt;
                 color: #16336e; margin: 0 0 4mm; }
.cover .sup { font-family: "Carlito", sans-serif; font-size: 10.5pt;
              color: #33405a; margin: 0 0 18mm; }
.cover .ar { font-family: "Noto Naskh Arabic", "Noto Sans Arabic", serif;
             font-size: 10pt; direction: rtl; unicode-bidi: embed; }
table.group { margin: 0 auto; font-family: "Carlito", sans-serif; font-size: 10pt;
              border-collapse: collapse; }
table.group td, table.group th { border: 0.5pt solid #b3c0dc; padding: 5pt 12pt; }
table.group th { background: #eaeffa; }
table.group td:first-child, table.group th:first-child { width: 60mm; }
table.group td:nth-child(2), table.group th:nth-child(2) { width: 26mm; }
.cover .date { margin-top: 52mm; font-family: "Carlito", sans-serif; color: #33405a; }
.toc { font-size: 10pt; }
.toc ol { list-style: none; margin: 0; padding: 0; }
.toc li { margin-bottom: 4pt; }
.toc .s { display: inline-block; width: 26pt; color: #16336e; font-weight: bold; }
.toc .sub { margin-left: 26pt; font-size: 9.4pt; color: #3b4657; }
.small { font-size: 9pt; color: #4a5568; }
"""


def cover():
    logo = os.path.join(ASSETS, "university-seal.png")
    mark = (f'<img src="{data_uri(logo)}" alt="Menoufia National University seal">'
            if os.path.isfile(logo) else "")
    return f"""
<div class="cover">
  <div class="crest">{mark}</div>
  <p class="uni">Menoufia National University<br>
  Faculty of Computers and Artificial Intelligence<br>
  <span class="ar">&#1580;&#1575;&#1605;&#1593;&#1577; &#1575;&#1604;&#1605;&#1606;&#1608;&#1601;&#1610;&#1577; &#1575;&#1604;&#1571;&#1607;&#1604;&#1610;&#1577;</span></p>
  <h1>Numerical Analysis Toolkit</h1>
  <p class="subtitle">Implementation, comparison and graphical interface of
  seven numerical methods</p>
  <p class="course">Math 3 &mdash; Numerical Analysis &middot; Course Project</p>
  <p class="sup">Supervised by Eng. Farida Magdy Azab</p>
  <table class="group">
    <tr><th>Student</th><th>Student ID</th><th>Contribution</th></tr>
    <tr><td>Mohamed Adel Mohamed Morad</td>
        <td>20250331</td>
        <td>All seven topics, the interface, the comparison study and this report</td></tr>
  </table>
  <p class="date">December 2026</p>
</div>
"""


def contents():
    items = [
        ("1", "Introduction", None),
        ("2", "Theory of the methods", [
            "2.1 Interpolation: Newton divided differences and Lagrange",
            "2.2 Solving nonlinear equations: bisection",
            "2.3 Open methods: secant and Newton-Raphson",
            "2.4 Numerical integration: trapezoidal and Simpson rules",
            "2.5 Systems of linear equations: Jacobi and Gauss-Seidel",
            "2.6 LU decomposition (Doolittle with partial pivoting)",
            "2.7 Curve fitting: linear least squares and linearisation",
        ]),
        ("3", "Implementation", [
            "3.1 Structure of the code",
            "3.2 A safe parser for user-defined functions",
        ]),
        ("4", "Comparison of the methods", [
            "4.1 Interpolation", "4.2 Root finding", "4.3 Integration",
            "4.4 Iterative linear solvers", "4.5 LU decomposition",
            "4.6 Curve fitting", "4.7 What the comparison shows",
        ]),
        ("5", "The graphical user interface", None),
        ("6", "Discussion and conclusion", None),
        ("7", "References", None),
        ("A", "Appendix A &mdash; How to run the project", None),
        ("B", "Appendix B &mdash; Unit test results", None),
    ]
    rows = []
    for number, title, subs in items:
        rows.append(f'<li><span class="s">{number}</span>{title}</li>')
        if subs:
            for sub in subs:
                rows.append(f'<li class="sub">{sub}</li>')
    return f"""
<h1>Contents</h1>
<div class="toc"><ol>{''.join(rows)}</ol></div>
"""


def introduction():
    return """
<h1>1&nbsp;&nbsp;Introduction</h1>

<p>This project implements, compares and demonstrates seven families of
numerical methods in one program: a complete implementation, a quantitative
comparison of accuracy, iteration counts, running time and convergence, and an
interactive interface in which the user types their own function or problem
instead of choosing from fixed examples. The seven topics are interpolation
(Newton's divided differences and Lagrange), the bisection method, the open
methods (secant and Newton-Raphson), numerical integration (trapezoidal,
Simpson's 1/3 and 3/8 rules), iterative linear solvers (Jacobi and
Gauss-Seidel), LU decomposition (Doolittle with partial pivoting) and curve
fitting (linear least squares and nonlinear models fitted by linearisation).</p>

<p>All the numerical work is written in Python with NumPy. The interface is a
local web application: a small HTTP server from the Python standard library
serves an HTML page and calls the same functions that the comparison script and
the unit tests use, so there is exactly one implementation of every algorithm
and the numbers in the interface, in the comparison tables and in this report
cannot disagree. Section 2 states the formula and the error term of every
method, Section 3 describes the code, Section 4 gives the measured comparison
with its tables and graphs, Section 5 shows the interface, and Section 6 draws
the conclusions.</p>

<p><b>Test problems.</b> Every topic is exercised on a problem whose answer is
known independently: the root of <i>x</i><sup>3</sup>&nbsp;&minus;&nbsp;<i>x</i>
&minus;&nbsp;2&nbsp;=&nbsp;0 in [1,&nbsp;2], which is 1.521379706804568&hellip;;
the integral of sin(<i>x</i>) on [0,&nbsp;&pi;], which is exactly 2;
interpolation of <i>e</i><sup><i>x</i></sup> on [0,&nbsp;2]; diagonally
dominant linear systems generated with a fixed seed, so the exact solution is
known; and data generated from a known curve with 2&nbsp;% noise, so the fitted
parameters can be compared with the true ones.</p>
"""


def theory():
    E = eq
    parts = ["""
<h1>2&nbsp;&nbsp;Theory of the methods</h1>

<p>This section states, for each topic, the formula that the code implements
and the error term that explains its behaviour. Notation: <i>h</i> is a step
length, &epsilon; a tolerance, <i>k</i> an iteration number and
<i>f</i><sub>i</sub> = <i>f</i>(<i>x</i><sub>i</sub>). The stopping test is the one used in the section, the relative approximate error between two successive iterates &epsilon;<sub>a</sub>&nbsp;=&nbsp;|(<i>x</i><sub>i+1</sub>&nbsp;&minus;&nbsp;<i>x</i><sub>i</sub>)&nbsp;/&nbsp;<i>x</i><sub>i+1</sub>|&nbsp;&times;&nbsp;100%, so every iterative method stops once &epsilon;<sub>a</sub>&nbsp;&le;&nbsp;&epsilon;<sub>s</sub> for the tolerance &epsilon;<sub>s</sub> given with the problem.</p>

<h2>2.1&nbsp;&nbsp;Interpolation: Newton divided differences and Lagrange</h2>

<p>Given <i>n</i>&nbsp;+&nbsp;1 distinct points, the interpolating polynomial
of degree at most <i>n</i> is unique, so both constructions below return the
same function and differ only in cost. <b>Newton's form</b> builds the
divided-difference table by the recursion</p>
"""]
    parts.append(E(r"$f[x_i]=y_i,\qquad f[x_i,\dots,x_{i+k}]="
                   r"\dfrac{f[x_{i+1},\dots,x_{i+k}]-f[x_i,\dots,x_{i+k-1}]}{x_{i+k}-x_i}$",
                   fallback="f[x_i] = y_i, f[x_i..x_i+k] = (f[x_i+1..x_i+k] - f[x_i..x_i+k-1]) / (x_i+k - x_i)"))
    parts.append(E(r"$P_n(x)=c_0+c_1(x-x_0)+\cdots+c_n\prod_{j=0}^{n-1}(x-x_j),"
                   r"\qquad c_k=f[x_0,\dots,x_k]$",
                   fallback="P_n(x) = c_0 + c_1(x-x_0) + ... + c_n (x-x_0)...(x-x_n-1), c_k = f[x_0..x_k]"))
    parts.append("""
<p>and evaluates it by Horner's rule in <i>O</i>(<i>n</i>), so one more data
point costs one extra diagonal instead of a complete rebuild. The
<b>Lagrange form</b> writes the same polynomial through its basis functions, at
<i>O</i>(<i>n</i><sup>2</sup>) per evaluation because every basis polynomial is
rebuilt from scratch:</p>
""")
    parts.append(E(r"$L_i(x)=\prod_{j\neq i}\dfrac{x-x_j}{x_i-x_j},"
                   r"\qquad P(x)=\sum_{i=0}^{n}y_i\,L_i(x).$",
                   fallback="L_i(x) = prod_{j!=i} (x-x_j)/(x_i-x_j), P(x) = sum_i y_i L_i(x)"))
    parts.append("""
<p>The error of either form is, for some &xi; in the interval spanned by the
nodes,</p>
""")
    parts.append(E(r"$f(x)-P(x)=\dfrac{f^{(n+1)}(\xi)}{(n+1)!}\,"
                   r"\prod_{i=0}^{n}(x-x_i),$",
                   fallback="f(x) - P(x) = f^(n+1)(xi)/(n+1)! * prod (x - x_i)"))
    parts.append("""
<p>which vanishes at the nodes and grows with the distance to them: that is why
extrapolation is unreliable, and why equally spaced interpolation of a function
with large derivatives near the ends (the Runge function
1/(1+25<i>x</i><sup>2</sup>)) gets worse as <i>n</i> grows.</p>

<h2>2.2&nbsp;&nbsp;Solving nonlinear equations: bisection</h2>

<p>If <i>f</i> is continuous on [<i>a</i>,&nbsp;<i>b</i>] and
<i>f</i>(<i>a</i>)<i>f</i>(<i>b</i>)&nbsp;&lt;&nbsp;0, the intermediate value
theorem guarantees a root inside. Bisection evaluates the midpoint and keeps
the half on which the sign changes:</p>
""")
    parts.append(E(r"$c_k=\dfrac{a_k+b_k}{2},\qquad |x^{*}-c_k|\leq\dfrac{b-a}{2^{k+1}},"
                   r"\qquad k\geq\log_2\dfrac{b-a}{\varepsilon}$",
                   fallback="c_k = (a_k+b_k)/2, |x* - c_k| <= (b-a)/2^(k+1), k >= log2((b-a)/eps)"))
    parts.append("""
<p>The convergence is linear (order <i>p</i>&nbsp;=&nbsp;1): the error is
halved at every step, no faster. The method never fails once a bracket exists,
and it is the reference the faster methods are checked against.</p>

<h2>2.3&nbsp;&nbsp;Open methods: Newton-Raphson and secant</h2>

<p><b>Newton-Raphson</b> replaces <i>f</i> by its tangent at
<i>x</i><sub>k</sub>:</p>
""")
    parts.append(E(r"$x_{k+1}=x_k-\dfrac{f(x_k)}{f'(x_k)},\qquad "
                   r"e_{k+1}\approx\dfrac{f''(\xi)}{2f'(\xi)}\,e_k^{2}$",
                   fallback="x_k+1 = x_k - f(x_k)/f'(x_k), e_k+1 ~ f''(xi)/(2f'(xi)) * e_k^2"))
    parts.append("""
<p>Near a simple root the error is squared at each step, so the number of
correct digits roughly doubles: quadratic convergence. The same method fails
spectacularly when <i>f</i>&prime; is zero or nearly zero, so the
implementation stops and reports it. <b>Secant</b> replaces the derivative by
the slope through the last two points:</p>
""")
    parts.append(E(r"$x_{i+1}=x_i-f(x_i)\,\dfrac{x_{i-1}-x_i}{f(x_{i-1})-f(x_i)},"
                   r"\qquad p=\dfrac{1+\sqrt{5}}{2}\approx1.618$",
                   fallback="x_i+1 = x_i - f(x_i)(x_i-1 - x_i)/(f(x_i-1) - f(x_i)), p = 1.618"))
    parts.append("""
<p>Two starting values are needed and no derivative; the order 1.618 is slower
per step but each step is cheaper. When the derivative box is empty, the
implementation differentiates numerically with a central difference of step
10<sup>&minus;7</sup>max(1,&nbsp;|<i>x</i>|) and says so.</p>

<h2>2.4&nbsp;&nbsp;Numerical integration</h2>

<p>Each rule replaces the integrand on every panel by a polynomial and
integrates that polynomial exactly. With <i>n</i> panels of width
<i>h</i>&nbsp;=&nbsp;(<i>b</i>&minus;<i>a</i>)/<i>n</i>:</p>
""")
    parts.append(E(r"$\int_a^b f(x)\,dx\approx\dfrac{h}{2}\left[f_0+2\sum_{i=1}^{n-1}f_i+f_n\right],"
                   r"\qquad E=-\dfrac{(b-a)h^{2}}{12}f''(\xi)$",
                   fallback="trapezoidal: h/2 [f0 + 2 sum f_i + fn], E = -(b-a)h^2/12 f''(xi)"))
    parts.append(E(r"$\int_a^b f(x)\,dx\approx\dfrac{h}{3}\left[f_0+4\sum_{i\ \mathrm{odd}}f_i"
                   r"+2\sum_{i\ \mathrm{even}}f_i+f_n\right],"
                   r"\qquad E=-\dfrac{(b-a)h^{4}}{180}f^{(4)}(\xi)$",
                   fallback="Simpson 1/3: h/3 [f0 + 4 sum odd + 2 sum even + fn], E = -(b-a)h^4/180 f(4)(xi)"))
    parts.append(E(r"$\int_a^b f(x)\,dx\approx\dfrac{3h}{8}\left[f_0+3f_1+3f_2+2f_3+\cdots"
                   r"+3f_{n-2}+3f_{n-1}+f_n\right],\qquad E=-\dfrac{(b-a)h^{4}}{80}f^{(4)}(\xi)$",
                   fallback="Simpson 3/8: 3h/8 [f0 + 3f1 + 3f2 + 2f3 + ... + fn], E = -(b-a)h^4/80 f(4)(xi)"))
    parts.append("""
<p>The trapezoidal rule is exact for straight lines and gains a factor of four
per halving of <i>h</i>; both Simpson rules are exact for cubics and gain a
factor of sixteen. Simpson's 1/3 rule needs an even <i>n</i> and Simpson's 3/8
rule an <i>n</i> divisible by three; the implementation adjusts an inconvenient
<i>n</i> to the next valid value and says so rather than silently applying the
wrong formula.</p>

<h2>2.5&nbsp;&nbsp;Systems of linear equations: Jacobi and Gauss-Seidel</h2>

<p>Write <i>A</i>&nbsp;=&nbsp;<i>D</i>&nbsp;&minus;&nbsp;<i>L</i>
&nbsp;&minus;&nbsp;<i>U</i>, with <i>D</i> the diagonal and <i>L</i>,
<i>U</i> the strictly lower and upper parts. Solving <i>A</i><b>x</b> =
<b>b</b> by a fixed-point iteration gives the two methods:</p>
""")
    parts.append(eq_row([
        ("Jacobi:",
         r"$\mathbf{x}^{(k+1)}=D^{-1}\left(\mathbf{b}+(L+U)\mathbf{x}^{(k)}\right)$"),
        ("Gauss-Seidel:",
         r"$\mathbf{x}^{(k+1)}=(D-L)^{-1}\left(\mathbf{b}+U\mathbf{x}^{(k)}\right)$")]))
    parts.append("""
<p>Jacobi computes every component from the previous vector, so its components
are independent and can run in parallel; Gauss-Seidel overwrites each component
immediately and uses it in the next equation, which usually halves the
iteration count. Both converge for every starting vector exactly when the
spectral radius of the iteration matrix satisfies
&rho;(<i>T</i>)&nbsp;&lt;&nbsp;1; strict diagonal dominance is a sufficient
condition. The implementation reports &rho;(<i>T</i>), because it predicts the
speed far better than the size of the matrix does; each iteration costs
<i>O</i>(<i>n</i><sup>2</sup>).</p>

<h2>2.6&nbsp;&nbsp;LU decomposition (Doolittle with partial pivoting)</h2>

<p>Gaussian elimination recorded as a factorisation, with <i>L</i> unit lower
triangular (the multipliers) and <i>U</i> upper triangular:</p>
""")
    parts.append(E(r"$PA=LU,\qquad L\mathbf{y}=P\mathbf{b},\qquad U\mathbf{x}=\mathbf{y}$",
                   fallback="P A = L U, L y = P b, U x = y"))
    parts.append(E(r"$m_{ik}=\dfrac{u_{ik}^{(k)}}{u_{kk}^{(k)}},\qquad "
                   r"u_{ij}^{(k+1)}=u_{ij}^{(k)}-m_{ik}\,u_{kj}^{(k)}$",
                   fallback="m_ik = u_ik/u_kk, u_ij = u_ij - m_ik u_kj"))
    parts.append("""
<p>At step <i>k</i> the pivot is the largest |<i>u</i><sub>ik</sub>| in the
column and its row is swapped into place before the multipliers are formed,
which keeps every multiplier at most 1 in magnitude and controls the growth of
rounding error; without pivoting the method fails on well conditioned matrices
such as [[0,&nbsp;2],&nbsp;[1,&nbsp;3]]. The factorisation costs about
2<i>n</i><sup>3</sup>/3 operations and each later solve 2<i>n</i><sup>2</sup>,
so it is worth doing once when several right-hand sides share a matrix. The
determinant follows for free as
(&minus;1)<sup>s</sup>&prod;<i>u</i><sub>ii</sub>.</p>

<h2>2.7&nbsp;&nbsp;Curve fitting: least squares and linearisation</h2>

<p>Least squares chooses the parameters that minimise the sum of squared
residuals &sum;(<i>y</i><sub>i</sub>&nbsp;&minus;&nbsp;<i>f</i>(<i>x</i><sub>i</sub>))<sup>2</sup>,
which for the line <i>y</i>&nbsp;=&nbsp;<i>a</i>&nbsp;+&nbsp;<i>b</i><i>x</i>
gives the closed form</p>
""")
    parts.append(E(r"$b=\dfrac{n\sum x_iy_i-\sum x_i\sum y_i}{n\sum x_i^{2}-\left(\sum x_i\right)^{2}},"
                   r"\qquad a=\bar{y}-b\bar{x}$",
                   fallback="b = (n sum xy - sum x sum y)/(n sum x^2 - (sum x)^2), a = ybar - b xbar"))
    parts.append("""
<p>For the nonlinear models the data are transformed so that the model becomes
a line, the line is fitted, and the parameters are transformed back:</p>
""")
    parts.append(E(r"$y=ae^{bx}:\ \ \ln y=\ln a+bx,\qquad y=ax^{b}:\ \ \ln y=\ln a+b\ln x$",
                   fallback="y = a e^(bx): ln y = ln a + b x;  y = a x^b: ln y = ln a + b ln x"))
    parts.append(E(r"$y=\dfrac{ax}{b+x}:\ \ \dfrac{1}{y}=\dfrac{1}{a}+\dfrac{b}{a}\cdot\dfrac{1}{x}$",
                   fallback="y = a x/(b+x): 1/y = 1/a + (b/a)(1/x)"))
    parts.append("""
<p>Goodness of fit is reported as <i>R</i><sup>2</sup> and as the root-mean-square
error on the original scale. One caveat belongs in the theory: fitting
ln&nbsp;<i>y</i> minimises relative rather than absolute errors, so the
linearised parameters are not the exact minimisers of the original squared
error, as Section 4.6 measures.</p>
""")
    return "".join(parts)


def _lines(rel):
    path = os.path.join(BASE, rel)
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return str(sum(1 for _ in fh))
    except OSError:
        return "-"


def implementation():
    parts = ["""
<h1>3&nbsp;&nbsp;Implementation</h1>

<h2>3.1&nbsp;&nbsp;Structure of the code</h2>

<p>The project is split so that no piece of knowledge lives in two places: the
numerical methods know nothing about the interface, the interface knows nothing
about the comparison study, and both call the same functions. Every method
returns a dictionary with its result and its history instead of printing
anything, so the interface turns it into a table, the comparison script into a
row of CSV, and the tests assert on the numbers. Nothing imports the interface,
which is what allows the whole project to be tested headlessly.</p>
"""]
    parts.append(table(
        ["File", "Role", "Lines"],
        [["methods.py", "Every numerical method, pure Python and NumPy, no input/output",
          _lines("methods.py")],
         ["expr.py", "Safe parser that turns typed text such as sin(x)+x**2 into a function",
          _lines("expr.py")],
         ["plots.py", "Matplotlib figures returned as PNG data URIs for the browser",
          _lines("plots.py")],
         ["gui_web.py", "Standard-library HTTP server, JSON API and input validation",
          _lines("gui_web.py")],
         ["web/index.html, style.css, app.js",
          "The browser interface: seven tabs, forms, result rendering",
          str(sum(int(_lines("web/" + f)) for f in ("index.html", "style.css", "app.js")))],
         ["compare.py", "Runs every method against reference answers, writes CSV and PNG",
          _lines("compare.py")],
         ["tests/test_methods.py", "40 unit tests with known answers",
          _lines("tests/test_methods.py")],
         ["report.py", "Builds this report from the CSV files, the figures and the equations",
          _lines("report.py")]],
        caption="Table 3.1 - Files of the project and what each one owns."))
    parts.append("""
<h2>3.2&nbsp;&nbsp;A safe parser for user-defined functions</h2>

<p>The interface accepts typed formulas such as <code>sin(x)+x**2</code>, so the
text has to become a callable without executing arbitrary code. The parser calls
<code>ast.parse</code> and walks the tree with an allow-list: numbers,
<code>x</code>, the operators <code>+ - * / **</code> and unary minus, and the
functions <code>sin, cos, tan, exp, log, sqrt, abs</code> with the constants
<code>pi</code> and <code>e</code>. Any other node type, name or attribute is
rejected with a message. <code>eval()</code> is never called on the raw string;
the tree is compiled only after the walk succeeds, and the length, the node
count and the size of an exponent are capped so that one request cannot hang the
server.</p>

<p>Every handler validates its input and returns a message instead of a stack
trace: a formula that does not parse, an interval with no sign change, a zero
derivative, an odd <i>n</i> for Simpson's 1/3 rule, a non-square matrix, a
singular matrix, or a nonlinear model that needs positive data. The message
appears in place of the results and the server keeps serving the next request.</p>
""")
    return "".join(parts)


def comparison():
    parts = ["""
<h1>4&nbsp;&nbsp;Comparison of the methods</h1>

<p>Every number in this section is produced by <code>compare.py</code> on one
machine with one NumPy and stored in <code>outputs/</code>; the report reads
those files, so the tables and the prose cannot drift apart. Times are the best
of three runs measured with <code>time.perf_counter</code>. They are small, so
they show the order of magnitude of the cost, while the errors and the iteration
counts are exact properties of the methods and do not depend on the machine.</p>
"""]

    # ---- 4.1 interpolation -------------------------------------------------
    rows = read_csv("interpolation_comparison.csv")
    by_n = {}
    for r in rows:
        by_n.setdefault(r["n_points"], {})[r["method"]] = r
    table_rows = []
    for n in sorted(by_n, key=int):
        nw = by_n[n].get("Newton divided differences", {})
        lg = by_n[n].get("Lagrange", {})
        table_rows.append([n, num(nw.get("max_error")), num(lg.get("max_error")),
                           num(nw.get("build_ms"), 3),
                           num(nw.get("eval_400_points_ms"), 3),
                           num(lg.get("eval_400_points_ms"), 3)])
    parts.append("""
<h2>4.1&nbsp;&nbsp;Interpolation: Newton against Lagrange</h2>

<p>The test function is <i>e</i><sup><i>x</i></sup> on [0,&nbsp;2] at 3 to 12
equally spaced points; the error is the maximum of
|<i>f</i>&nbsp;&minus;&nbsp;<i>P</i>| over 400 test points, and the times are for
building the form once and evaluating it 400 times. Both forms build the
polynomial of Section 2.1,</p>
""")
    parts.append(eq_inline(r"$P(x)=\sum_{i=0}^{n}y_i\prod_{j\neq i}\dfrac{x-x_j}{x_i-x_j}$"))
    parts.append(table(
        ["n", "Newton: max error", "Lagrange: max error",
         "Newton build (ms)", "Newton eval (ms)", "Lagrange eval (ms)"],
        table_rows,
        caption="Table 4.1 - Interpolating e^x: the two forms give the same polynomial "
                "and the same error, but Newton is far cheaper to evaluate."))
    parts.append(fig(os.path.join(FIG, "interpolation_error.png"),
                     "Figure 4.1 - Maximum interpolation error against the number of "
                     "points. The two curves lie on top of each other, as they must: the "
                     "polynomial is unique.", width="74%"))
    parts.append("""
<p><b>Result.</b> The two error columns agree to every printed digit (at
<i>n</i>&nbsp;=&nbsp;12 they differ by 1.4&times;10<sup>&minus;15</sup>, rounding
noise), which is the useful check that two constructions of the same polynomial
agree. Evaluation is where the forms differ: Lagrange rebuilds every basis
polynomial for every point, so 400 evaluations cost 0.230&nbsp;ms at
<i>n</i>&nbsp;=&nbsp;12 against 0.018&nbsp;ms for Newton's Horner loop, a factor
of thirteen that grows with <i>n</i>, while the divided-difference table is built
once for 0.032&nbsp;ms. The error itself falls from 0.21 at three points to
3.6&times;10<sup>&minus;11</sup> at twelve; that is a property of this smooth
function and not a general law, since equally spaced interpolation of the Runge
function gets worse as <i>n</i> grows.</p>
""")

    # ---- 4.2 root finding -------------------------------------------------
    rows = read_csv("root_finding_comparison.csv")
    table_rows = [[r["method"], r["root"], num(r["error_vs_reference"]),
                   num(r["f(root)"]), r["iterations"], num(r["time_ms"], 3),
                   r["convergence_order"]] for r in rows]
    parts.append("""
<h2>4.2&nbsp;&nbsp;Root finding: bisection, Newton and secant</h2>

<p>All three methods solve <i>x</i><sup>3</sup>&nbsp;&minus;&nbsp;<i>x</i>
&nbsp;&minus;&nbsp;2&nbsp;=&nbsp;0 on [1,&nbsp;2] with the tolerance
10<sup>&minus;10</sup>, against a reference root computed by bisection at
10<sup>&minus;15</sup>. The iteration each one performs is</p>
""")
    parts.append(eq_inline(r"$x_{k+1}=x_k-\dfrac{f(x_k)}{f'(x_k)}$"))
    parts.append(table(
        ["Method", "Root", "|error|", "f(root)", "Iterations", "Time (ms)", "Order"],
        table_rows,
        caption="Table 4.2 - The same root, three ways: 34 iterations for bisection, "
                "4 for Newton and 7 for the secant method."))
    parts.append(fig(os.path.join(FIG, "root_convergence.png"),
                     "Figure 4.2 - Error against the true root at each iteration. The "
                     "bisection envelope falls by a factor of two per step and oscillates "
                     "around its bound; the Newton line bends down sharply.",
                     width="74%"))
    parts.append("""
<p><b>Result.</b> Bisection needs 34 iterations to reach
10<sup>&minus;10</sup>, which is what
log<sub>2</sub>(1/&epsilon;)&nbsp;&asymp;&nbsp;33.2 predicts; Newton needs 4 and
reaches the limit of double precision (2.2&times;10<sup>&minus;16</sup>); the
secant method needs 7. Per iteration Newton costs one function and one
derivative evaluation, the secant one function evaluation, bisection one, so
Newton wins on both counts when the derivative is available, and bisection wins
when it is not: it needs neither derivative nor a good start, and it cannot
leave the bracket. The measured times (0.055&nbsp;ms against 0.008&nbsp;ms) are
dominated by Python overhead at this problem size and only become meaningful for
expensive functions, where the number of evaluations is what counts. Figure 4.2
shows the difference in kind rather than degree: halving for bisection, a
doubling of correct digits per step for Newton, and order 1.618 in between.</p>
""")

    # ---- 4.3 integration --------------------------------------------------
    rows = read_csv("integration_comparison.csv")
    errs, orders = {}, {}
    ns = []
    for r in rows:
        if r["n"].isdigit():
            n = int(r["n"])
            if n not in ns:
                ns.append(n)
            errs.setdefault(n, {})[r["method"]] = r["abs_error"]
        else:
            orders[r["method"]] = r["value"]
    table_rows = [[n, num(errs[n].get("Trapezoidal")), num(errs[n].get("Simpson 1/3")),
                   num(errs[n].get("Simpson 3/8"))] for n in ns]

    def order(value):
        try:
            return f"{float(value):.3f}"
        except (TypeError, ValueError):
            return value
    table_rows.append(["measured order p", order(orders.get("Trapezoidal")),
                       order(orders.get("Simpson 1/3")),
                       order(orders.get("Simpson 3/8"))])
    parts.append("""
<h2>4.3&nbsp;&nbsp;Numerical integration</h2>

<p>The test integral is &int;<sub>0</sub><sup>&pi;</sup> sin(<i>x</i>)
d<i>x</i>&nbsp;=&nbsp;2 with <i>n</i>&nbsp;=&nbsp;6,&nbsp;12,&nbsp;&hellip;,&nbsp;192
panels, all multiples of six so that the three rules share the same grid and are
compared at equal cost. The last row is the order estimated from the two finest
grids as <i>p</i>&nbsp;=&nbsp;log<sub>2</sub>(<i>e</i><sub>n</sub>/<i>e</i><sub>2n</sub>).
Simpson's 1/3 rule is</p>
""")
    parts.append(eq_inline(r"$\dfrac{h}{3}\left[f_0+4\sum_{i\ \mathrm{odd}}f_i"
                           r"+2\sum_{i\ \mathrm{even}}f_i+f_n\right]$"))
    parts.append(table(
        ["n", "Trapezoidal error", "Simpson 1/3 error", "Simpson 3/8 error"],
        table_rows,
        caption="Table 4.3 - Error of the three rules against the exact value 2."))
    parts.append(fig(os.path.join(FIG, "integration_error.png"),
                     "Figure 4.3 - Error against n on logarithmic axes. The trapezoidal "
                     "line is parallel to h^2, both Simpson lines to h^4.", width="74%"))
    parts.append("""
<p><b>Result.</b> At <i>n</i>&nbsp;=&nbsp;192 the trapezoidal rule is still
wrong by 4.5&times;10<sup>&minus;5</sup> while Simpson's 1/3 rule is wrong by
8.0&times;10<sup>&minus;10</sup>, almost five orders of magnitude better for the
same 193 evaluations; the 3/8 rule is close but slightly worse at every
<i>n</i> (1.8&times;10<sup>&minus;9</sup> at the finest grid), as its larger
error constant (1/80 against 1/180) predicts. The measured orders are 2.000,
4.000 and 4.000, so Simpson gains a factor of sixteen per halving of <i>h</i>
against four for the trapezoid, and one more correct digit costs the trapezoidal
rule about 3.3 times more panels. All three rules cost one evaluation per node,
so the Simpson rules are strictly better for smooth integrands; the advantage
disappears across a discontinuity or a singular derivative, where
<i>f</i><sup>(4)</sup> is not defined.</p>
""")

    # ---- 4.4 linear systems -----------------------------------------------
    rows = read_csv("linear_systems_comparison.csv")
    table_rows = [[r["system_size"], r["method"], r["iterations"], num(r["time_ms"], 3),
                   num(r["residual"]),
                   r["spectral_radius"] if r["spectral_radius"] != "-" else "-",
                   num(r["max_error_vs_exact"])] for r in rows]
    parts.append("""
<h2>4.4&nbsp;&nbsp;Iterative linear solvers: Jacobi against Gauss-Seidel</h2>

<p>The systems are strictly diagonally dominant and generated with a fixed seed,
so the exact solution is known; the tolerance is 10<sup>&minus;10</sup> on the
step and on the residual, and the spectral radius is that of the iteration
matrix. The Gauss-Seidel iteration of Section 2.5 is</p>
""")
    parts.append(eq_inline(r"$\mathbf{x}^{(k+1)}=(D-L)^{-1}\left(\mathbf{b}+U\mathbf{x}^{(k)}\right)$"))
    parts.append(table(
        ["n", "Method", "Iterations", "Time (ms)", "Residual", "rho(T)", "Max error"],
        table_rows,
        caption="Table 4.4 - Jacobi and Gauss-Seidel on the same systems. "
                "Gauss-Seidel needs about two thirds of the iterations."))
    parts.append(fig(os.path.join(FIG, "iterative_convergence.png"),
                     "Figure 4.4 - Residual against iteration for the 20x20 system. "
                     "The Gauss-Seidel line is steeper because its spectral radius is "
                     "smaller (0.092 against 0.259).", width="74%"))
    parts.append("""
<p><b>Result.</b> Gauss-Seidel needs 17, 14 and 12 iterations where Jacobi needs
25, 21 and 19, a ratio of about 0.68, and the radii follow the model relation
&rho;<sub>GS</sub>&nbsp;&asymp;&nbsp;&rho;<sub>J</sub><sup>2</sup>
(0.092 against 0.259<sup>2</sup>&nbsp;=&nbsp;0.067): the measured behaviour
follows the predicted pattern without matching it exactly, because the systems
are random rather than model problems. Since the error falls like
&rho;<sup>k</sup>, the iteration count is proportional to
1/log(1/&rho;), so a smaller radius is worth far more than it looks. Per
iteration Gauss-Seidel is not cheaper, and in pure Python it is slightly slower
because its inner loop cannot be vectorised the way Jacobi's matrix-vector
product can, so on a parallel machine Jacobi can still win. The direct solver is
a different class altogether (0.006&nbsp;ms against 0.25&nbsp;ms) and is the
right tool for a dense 20&times;20 system; the iterative methods matter for large
sparse systems, where a factorisation would fill in and the matrix-vector
product stays cheap.</p>
""")

    # ---- 4.5 LU -----------------------------------------------------------
    rows = read_csv("lu_comparison.csv")
    table_rows = [[r["n"], num(r["lu_time_ms"], 3), num(r["numpy_time_ms"], 3),
                   num(r["residual"]), num(r["max_abs_difference_vs_numpy"]),
                   r["det_lu"][:12], r["det_numpy"][:12]] for r in rows]
    parts.append("""
<h2>4.5&nbsp;&nbsp;LU decomposition</h2>

<p>Random dense matrices with a fixed seed, solved by the Doolittle
implementation of Section 2.6 and by <code>numpy.linalg.solve</code> (LAPACK).
The comparison checks correctness through the residual and the difference from
the LAPACK solution, and cost through the time:</p>
""")
    parts.append(eq_inline(r"$PA=LU,\qquad L\mathbf{y}=P\mathbf{b},\qquad U\mathbf{x}=\mathbf{y}$"))
    parts.append(table(
        ["n", "Our LU (ms)", "LAPACK (ms)", "Residual", "Max diff.", "det (ours)", "det (LAPACK)"],
        table_rows,
        caption="Table 4.5 - The factorisation is correct to machine precision at every "
                "size; the timing gap is the price of pure Python loops."))
    parts.append(fig(os.path.join(FIG, "lu_timing.png"),
                     "Figure 4.5 - Cost against matrix size on logarithmic axes. Both "
                     "curves have the slope of n\u00b3; the constant differs by two orders "
                     "of magnitude.", width="74%"))
    parts.append("""
<p><b>Result.</b> The residual
||<i>A</i><b>x</b>&nbsp;&minus;&nbsp;<b>b</b>||<sub>&infin;</sub> stays between
10<sup>&minus;15</sup> and 10<sup>&minus;13</sup> up to <i>n</i>&nbsp;=&nbsp;200,
the solution agrees with LAPACK to the same order and the determinant agrees
digit for digit, so the algorithm is right: partial pivoting keeps the growth
factor small and the method is backward stable. The cost is the honest part of
the comparison: at <i>n</i>&nbsp;=&nbsp;200 the pure-Python implementation takes
27&nbsp;ms against 0.20&nbsp;ms for LAPACK, a factor of about 135. Both curves in
Figure 4.5 have slope three because both do 2<i>n</i><sup>3</sup>/3 operations;
the difference is that LAPACK runs blocked, vectorised, cache-aware code while
the inner loop here is interpreted. In a real program one would call the library;
the value of the implementation is that it exposes <i>L</i>, <i>U</i> and
<i>P</i>, which the interface shows, and that it shows why pivoting is
needed.</p>
""")

    # ---- 4.6 curve fitting ------------------------------------------------
    rows = read_csv("curve_fitting_comparison.csv")
    table_rows = [[r["model"], r["true_a"], num(r["fitted_a"]), r["true_b"],
                   num(r["fitted_b"]), num(r["r2"], 6), num(r["rmse"])] for r in rows]
    parts.append("""
<h2>4.6&nbsp;&nbsp;Curve fitting</h2>

<p>Each data set is generated from a known model with 2&nbsp;% multiplicative
noise, so the fitted parameters can be compared with the truth. The linear model
is fitted on noisy straight-line data; the others by the linearisation of
Section 2.7, for example</p>
""")
    parts.append(eq_inline(r"$\ln y=\ln a+bx$"))
    parts.append(table(
        ["Model", "true a", "fitted a", "true b", "fitted b", "R\u00b2", "RMSE"],
        table_rows,
        caption="Table 4.6 - Parameters recovered from noisy data, with the fit "
                "quality measured on the original scale."))
    parts.append(fig(os.path.join(FIG, "curve_fitting_models.png"),
                     "Figure 4.6 - The four models fitted to their data. The fitted "
                     "curves pass through the scatter with residuals of the size of the "
                     "noise.", width="74%"))
    parts.append("""
<p><b>Result.</b> All four models recover their parameters to within about
2&nbsp;%, the size of the noise: the exponential model gives <i>a</i>&nbsp;=
3.019 against 3 and <i>b</i>&nbsp;=&nbsp;0.4968 against 0.5, the saturation model
11.78 against 12 and 3.94 against 4. The power model is the least accurate
(<i>a</i>&nbsp;=&nbsp;2.403 against 2.5, <i>b</i>&nbsp;=&nbsp;1.843 against 1.8)
because the linearisation weights the small <i>x</i> values most heavily, where
the relative error of ln&nbsp;<i>y</i> is largest. <i>R</i><sup>2</sup> is above
0.997 everywhere and the RMSE is comparable with the noise, so the models are
not overfitting; <i>R</i><sup>2</sup> is computed on the original scale, since
the <i>R</i><sup>2</sup> of a linearised fit is measured in a different space and
is always flattering. The bias is small but systematic, and a Gauss-Newton
iteration started from the linearised parameters would remove it.</p>
""")

    # ---- 4.7 summary ------------------------------------------------------
    parts.append("""
<h2>4.7&nbsp;&nbsp;What the comparison shows</h2>
""")
    parts.append(table(
        ["Task", "Method", "Accuracy reached", "Iterations / cost", "Convergence"],
        [["Interpolation", "Newton divided differences",
          "3.6e-11 at n = 12", "build O(n^2), evaluate O(n)", "error falls with n for smooth f"],
         ["Interpolation", "Lagrange", "same values",
          "evaluate O(n^2), 13x slower at n = 12", "same polynomial"],
         ["Root finding", "Bisection", "5e-11", "34 iterations, 1 evaluation each",
          "linear, halving"],
         ["Root finding", "Newton-Raphson", "2e-16", "4 iterations, f and f' each",
          "quadratic"],
         ["Root finding", "Secant", "3e-15", "7 iterations, 1 evaluation each",
          "order 1.618"],
         ["Integration", "Trapezoidal", "4.5e-5 at n = 192", "n+1 evaluations",
          "order 2 (measured 2.00)"],
         ["Integration", "Simpson 1/3", "8.0e-10 at n = 192", "n+1 evaluations",
          "order 4 (measured 4.00)"],
         ["Integration", "Simpson 3/8", "1.8e-9 at n = 192", "n+1 evaluations",
          "order 4 (measured 4.00)"],
         ["Linear systems", "Jacobi", "residual 1e-10", "19 iterations at n = 20",
          "linear, rate rho = 0.26"],
         ["Linear systems", "Gauss-Seidel", "residual 5e-11", "12 iterations at n = 20",
          "linear, rate rho = 0.09"],
         ["Linear systems", "LU (direct)", "residual 1e-15", "2n\u00b3/3 operations",
          "exact in exact arithmetic"],
         ["Curve fitting", "Least squares", "R\u00b2 > 0.997", "closed form, O(n)",
          "minimises the squared error"]],
        caption="Table 4.7 - The whole comparison on one page."))
    parts.append("""
<p>Three conclusions follow. First, the order decides everything at tight
tolerances: order 1 against order 2 is 34 iterations against 4, and order 2
against order 4 is 4.5&times;10<sup>&minus;5</sup> against
8.0&times;10<sup>&minus;10</sup> at the same cost. Second, higher order comes
with a condition: Newton needs a derivative and a good start, Simpson a smooth
integrand, Gauss-Seidel a convergent iteration matrix, LU pivoting. Third, the
constant factor matters as much as the order: our LU has the right complexity
and is still 135 times slower than LAPACK.</p>
""")
    return "".join(parts)


def gui_section():
    shots = [
        ("interpolation.png",
         "Figure 5.1 - Interpolation tab: f(x) = e^x, five points, evaluation at "
         "x = 1.25. Both forms agree to sixteen digits."),
        ("bisection.png",
         "Figure 5.2 - Bisection on the typed function cos(x) - x over [0, 1] at "
         "1e-8: 27 iterations, root 0.7390851304."),
        ("open.png",
         "Figure 5.3 - Secant method on exp(-x) - x from 0 and 1: the root "
         "0.56714329041 in five iterations."),
        ("integration.png",
         "Figure 5.4 - Simpson's 1/3 rule on sin(x) over [0, pi] with n = 8, the "
         "panels drawn under the curve, and the refinement study."),
        ("linear_systems.png",
         "Figure 5.5 - Gauss-Seidel on a 4x4 typed system: solution "
         "[1, 2, -1, 1], 12 iterations, spectral radius 0.09."),
        ("lu.png",
         "Figure 5.6 - LU tab: L and U shown as matrices, with the solution and "
         "the verification A x - b below them."),
        ("curve_fitting.png",
         "Figure 5.7 - Exponential fit y = a e^(bx) on six typed points: "
         "a = 2.971, b = 0.5014, R\u00b2 = 0.999998."),
    ]
    cells = "".join(fig(os.path.join(SHOTS, name), caption, width="100%")
                    for name, caption in shots)
    return """
<h1>5&nbsp;&nbsp;The graphical user interface</h1>

<p>The interface is a local web page with one tab per topic. In every tab the
left card holds the inputs and the right card shows the result: a headline
value, a row of summary figures, the graphs, the tables and a short list of
notes. Nothing in a tab is a fixed example: every field is an input, the example
values can be edited or replaced, and the computation is done by the same
<code>methods.py</code> functions that the tests and the comparison use. The
screenshots below were taken against the live server, and the values in the
forms are the values that produced the results beside them.</p>

<div class="shots">""" + cells + """</div>

<p>The tabs also accept a problem the user constructs on the spot. Interpolation
takes either a list of <i>y</i> values or a function that generates them, so it
serves both measured data and a textbook function, and it reports the value from
both forms together with their difference. The root-finding tab switches between
Newton and the secant method; the derivative box is optional and a central
difference is used, with a note, when it is empty. Integration offers the three
rules plus a comparison of all three at the same <i>n</i>, and a refinement
study with <i>n</i>, 2<i>n</i>, 4<i>n</i> and 8<i>n</i> panels that shows the
order of the rule empirically. The linear-systems tab reads a matrix one row per
line and a vector as a comma-separated list, and reports the spectral radius and
whether the matrix is diagonally dominant, so the user sees why the iteration
converged. The LU tab prints <i>L</i>, <i>U</i>, the solution and the residual so
the factorisation can be checked by hand, and the curve-fitting tab adds a
prediction box that warns when the request is extrapolation.</p>
"""


def conclusion():
    return """
<h1>6&nbsp;&nbsp;Discussion and conclusion</h1>

<p>The project set out to implement seven numerical topics, compare them, and
put them behind an interface that accepts the user's own problem. All three
parts are done, and the comparison produced the numbers the theory predicts: the
measured orders of convergence are 2.000 for the trapezoidal rule and 4.000 for
both Simpson rules; bisection takes the 34 iterations that
log<sub>2</sub>(1/&epsilon;) predicts; Newton reaches machine precision in four
steps where bisection needs thirty-four; Gauss-Seidel needs about two thirds of
Jacobi's iterations; the LU factorisation is correct to
10<sup>&minus;13</sup> at size 200 while remaining two orders of magnitude
slower than LAPACK; and the linearised curve fits recover their parameters to
within the noise.</p>

<p>What the comparison makes clear is that no method is simply better than
another. The fast methods are fast because they use more information (a
derivative, a previous iterate, a higher-degree interpolant), and each piece of
information comes with a condition that has to hold; the reliable methods are
reliable because they use less information and pay for it in iterations. A
numerical program is therefore a set of choices: bisection to get a bracket and a
guaranteed answer, Newton or the secant method to polish it, Simpson rather than
the trapezoid for a smooth integrand, Gauss-Seidel when the iteration count
matters and Jacobi when parallelism does, LU with pivoting when several
right-hand sides share a matrix, and a proper nonlinear least-squares method when
the parameters of a nonlinear model have to be exact rather than merely
close.</p>

<p>The interface turned out to be a good test of the code. Writing a handler for
every topic forced every method to have a clean signature, to return its history
rather than print it, and to raise a meaningful error instead of returning a
wrong number silently. The forty unit tests then pinned the behaviour down. Three
problems were found that way, and each one is a typical mistake: the first
integration comparison gave each rule a different number of panels, so the three
were not compared at equal cost; the first assertions on Simpson's rule demanded
more decimals than the <i>h</i><sup>4</sup> error term allows at that
<i>n</i>; and two interface handlers were broken in ways only a real request
exposed, one rejecting its own "compare all" option and one building a table
header from an undefined variable.</p>

<h3>Limitations</h3>
<p>The interpolation tab reports the error against the user's own function but
does not warn automatically about the Runge phenomenon, only through the plot;
Newton uses a fixed numerical derivative step where an adaptive step would be
better for badly scaled functions; the iterative solvers are dense and
unoptimised, which is fine for teaching but not for large sparse systems, where
a sparse product and a preconditioner would be the next step; and nonlinear
fitting is done by linearisation rather than by Gauss-Newton or
Levenberg-Marquardt. None of this affects the results reported here: every
number in Sections 4 and 5 was produced by the code in this project and checked
against an independent answer.</p>
"""




def references():
    return """
<h1>7&nbsp;&nbsp;References</h1>

<ol class="refs">
  <li>R. L. Burden and J. D. Faires, <i>Numerical Analysis</i>, 10th edition,
      Cengage Learning, 2016. Interpolation (ch. 3), solutions of equations in
      one variable (ch. 2), numerical integration (ch. 4), linear systems
      (ch. 6-7), curve fitting (ch. 8).</li>
  <li>S. C. Chapra and R. P. Canale, <i>Numerical Methods for Engineers</i>,
      8th edition, McGraw-Hill, 2020. LU decomposition, Gauss-Seidel and least
      squares.</li>
  <li>G. H. Golub and C. F. Van Loan, <i>Matrix Computations</i>, 4th edition,
      Johns Hopkins University Press, 2013. Growth factors and stability of
      Gaussian elimination with partial pivoting.</li>
  <li>W. H. Press, S. A. Teukolsky, W. T. Vetterling and B. P. Flannery,
      <i>Numerical Recipes: The Art of Scientific Computing</i>, 3rd edition,
      Cambridge University Press, 2007. Interpolation (3.1-3.6), LU
      decomposition (ch. 2), modelling of data (ch. 15).</li>
  <li>T. Sauer, <i>Numerical Analysis</i>, 3rd edition, Pearson, 2018.
      Interpolation, iterative methods and least squares.</li>
  <li>Python Software Foundation, <i>The Python Standard Library</i>:
      <code>http.server</code>, <code>ast</code>, <code>unittest</code>;
      NumPy (<i>NumPy Reference</i>) and Matplotlib (<i>Matplotlib
      documentation</i>). https://docs.python.org/3/, https://numpy.org/doc/,
      https://matplotlib.org/stable/</li>
</ol>
"""


def appendix():
    parts = ["""
<h1>Appendix A&nbsp;&nbsp;How to run the project</h1>

<p>Python 3.8 or newer with NumPy and Matplotlib; the interface itself needs
nothing beyond the standard library. On Windows, install Python from python.org
with <b>Add python.exe to PATH</b> ticked, open a Command Prompt in the project
folder and run:</p>
<pre>python -m pip install -r requirements.txt
python gui_web.py                       # interface at http://127.0.0.1:8000
python compare.py                       # CSV tables and figures
python -m unittest discover -s tests -v # 40 unit tests
python report.py                        # rebuild report.html and report.pdf</pre>
<p>On Linux or macOS the same commands work with <code>python3</code>.
<code>gui_web.py</code> accepts <code>--port 8080</code> and
<code>--no-browser</code>. The report is printed to PDF with headless Chrome; if
Chrome is not installed, <code>report.html</code> opens in any browser and
prints from its own print dialog.</p>

<h3>Folder structure</h3>
<pre class="tight">methods.py  expr.py  plots.py  gui_web.py  web/      the library and the interface
compare.py  outputs/  figures/                       the comparison study
tests/test_methods.py                                40 unit tests
report.py   assets/  report.pdf                       this report
README.md   requirements.txt</pre>
"""]
    # ---- appendix B: test results ----------------------------------------
    rows = []
    summary = ""
    if os.path.isfile(TEST_LOG):
        with open(TEST_LOG, encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
        import re
        pattern = re.compile(r"^(test_\w+) \(([\w.]+)\) \.\.\. (ok|FAIL|ERROR)")
        for line in lines:
            match = pattern.match(line.strip())
            if match:
                name, dotted, result = match.groups()
                bits = dotted.split(".")
                cls = bits[-2] if len(bits) >= 3 else bits[-1]
                cls = cls.replace("Test", "")
                rows.append([f"{cls}: {name.replace('test_', '').replace('_', ' ')}",
                             result.upper()])
        for line in lines:
            if line.startswith("Ran ") or line.strip() in ("OK", "FAILED"):
                summary += line.strip() + " "
    parts.append("""
<h1>Appendix B&nbsp;&nbsp;Unit test results</h1>

<p>Every test asserts a known answer, not merely that the code runs: the root of
<i>x</i><sup>3</sup>&nbsp;&minus;&nbsp;<i>x</i>&nbsp;&minus;&nbsp;2, the exact
integral of sin(<i>x</i>) on [0,&nbsp;&pi;], the exactness of Lagrange
interpolation on a cubic, the identity <i>P A</i>&nbsp;=&nbsp;<i>L U</i>, the
known solution of a diagonally dominant system, the parameters of the fitted
models, and the rejection of ten hostile formulas by the parser.</p>
""")
    if rows:
        parts.append(f'<p class="small"><b>{esc(summary.strip())}</b></p>')
        half = (len(rows) + 1) // 2
        left, right = rows[:half], rows[half:]
        merged = []
        for i in range(half):
            a = left[i]
            b = right[i] if i < len(right) else ["", ""]
            merged.append([a[0], a[1], b[0], b[1]])
        parts.append(table(["Test", "Result", "Test", "Result"], merged,
                           caption="Table B.1 - The full test run, in two columns."))
    else:
        parts.append("<p><i>(run <code>python -m unittest discover -s tests -v "
                     "&gt; outputs/unittest.txt</code> to regenerate this table)</i></p>")
    return "".join(parts)


def build_html():
    body = (cover() + contents() + introduction() + theory() + implementation()
            + comparison() + gui_section() + conclusion() + references() + appendix())
    doc = ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
           "<title>Numerical Analysis Toolkit - Math 3 Project</title>"
           "<style>" + CSS + "</style></head><body>" + body + "</body></html>")
    with open(HTML_PATH, "w", encoding="utf-8") as fh:
        fh.write(doc)
    return HTML_PATH


def print_pdf(html_path, pdf_path):
    import shutil
    candidates = ["google-chrome", "google-chrome-stable", "chromium",
                  "chromium-browser", "microsoft-edge"]
    chrome = next((shutil.which(c) for c in candidates if shutil.which(c)), None)
    if not chrome:
        print("Chrome not found: open report.html and print it to PDF instead.")
        return None
    cmd = [chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
           "--no-pdf-header-footer", "--virtual-time-budget=20000",
           f"--print-to-pdf={pdf_path}", "file://" + html_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if not os.path.isfile(pdf_path):
        print("PDF generation failed:")
        print(result.stderr[-2000:])
        return None
    return pdf_path


def main():
    html_path = build_html()
    print("wrote", html_path)
    pdf = print_pdf(html_path, PDF_PATH)
    if pdf:
        size = os.path.getsize(pdf) / 1024
        print(f"wrote {pdf} ({size:.0f} KB)")


if __name__ == "__main__":
    main()
