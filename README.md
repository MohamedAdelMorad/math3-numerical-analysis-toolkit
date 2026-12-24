# Numerical Analysis Toolkit

A Python toolkit for seven Math 3 numerical-analysis topics, with reference tests and a browser interface for trying your own inputs.
It covers interpolation, root finding, integration, linear systems, LU decomposition and curve fitting.

**Course:** Math 3, Numerical Analysis  
**Team member:** Mohamed Adel Mohamed Morad, ID `20250331` (Menoufia National University)

## Contents

- [Project layout](#project-layout)
- [Install and run](#install-and-run)
- [Study outputs and tests](#study-outputs-and-tests)
- [Screenshots](#screenshots)
- [Report](#report)

## Project layout

```text
.
├── assets/university-seal.png
├── compare.py                 Run the comparison study
├── expr.py                    Safe parser for user-entered expressions
├── gui_web.py                 Local server for the browser interface
├── methods.py                 Numerical method implementations
├── plots.py                   Figures used by the interface
├── report.pdf                 Project report
├── report.py                  Rebuild the report from generated study files
├── requirements.txt
├── screenshots/               Interface screenshots
├── tests/test_methods.py      Unit tests with known answers
└── web/                       Browser interface (HTML, CSS and JavaScript)
```

## Install and run

Requires Python 3.8 or newer. Create and activate a virtual environment, then install the two packages:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Start the interface from the project root:

```bash
python gui_web.py
```

Open <http://127.0.0.1:8000>. To choose another port or skip opening a browser, run `python gui_web.py --port 8080 --no-browser`.

The interface has seven tabs. Enter a function, interval, matrix, vector or data points; each tab shows a result, notes and plots. The expression parser uses an allow-list and does not use `eval` on entered formulas.

## Study outputs and tests

Run the comparison study to generate CSV summaries and figures under `outputs/` and `figures/`:

```bash
python compare.py
```

Examples of reference cases covered by the tests include the root of `x**3 - x - 2` (about `1.5213797068`), the integral of `sin(x)` from `0` to `pi` (`2`), and the LU factorization identity `P A = L U`. The test suite contains 40 cases:

```bash
python -m unittest discover -s tests -v
```

## Screenshots

### Interface

![Toolkit home screen](screenshots/open.png)

### Numerical methods

![Bisection solver](screenshots/bisection.png)

![Interpolation](screenshots/interpolation.png)

![Numerical integration](screenshots/integration.png)

![Linear systems](screenshots/linear_systems.png)

![LU decomposition](screenshots/lu.png)

![Curve fitting](screenshots/curve_fitting.png)

## Report

The included `report.pdf` contains the theory, method formulas and error terms, comparison study, interface, and conclusions. To rebuild it after regenerating the comparison outputs:

```bash
python compare.py
python report.py
```

`report.py` writes `report.html` and uses headless Chrome to print `report.pdf`. If Chrome is unavailable, open `report.html` in a browser and print it to PDF.
