# LP & Integer Programming Optimization Lab

Interactive Streamlit workbench for Linear Programming (LP), pure Integer Programming (IP), and Mixed-Integer Linear Programming (MILP).

## Features
- Select LP, IP or MILP; maximize or minimize.
- Configure 1–20 decision variables and 1–30 constraints.
- Edit objective and constraint coefficients.
- Use `<=`, `>=` and `=` constraints.
- Set lower/upper bounds and Continuous, Integer or Binary domains.
- Solve using SciPy's HiGHS-backed `linprog` and `milp` interfaces.
- Inspect objective value, variable values, constraint LHS, slack/surplus and feasibility.
- Review objective contribution by variable and MILP gap/node diagnostics.
- Plot constraint boundaries and the solution for two-variable models.
- Export solution and constraint reports to CSV.

## Model form
Optimize `z = c1*x1 + ... + cn*xn`, subject to linear rows `a_i1*x1 + ... + a_in*xn (<=, >=, =) b_i`, variable bounds and domains.

LP variables are continuous; IP variables are integer or binary; MILP permits a mixture.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Example
Maximize `3x1 + 5x2`, subject to `2x1 + x2 <= 10`, `x1 + 2x2 <= 8`, `x1,x2 >= 0`. Run as LP, then set both variables to Integer and compare.

## Solver details
- LP: `scipy.optimize.linprog(method="highs")`.
- IP/MILP: `scipy.optimize.milp` with integrality constraints.
- MIP gap and node count are displayed when available.

## Limitations
Linear objectives and constraints only; nonlinear, quadratic, stochastic and multi-objective models are not supported directly. A feasible MILP incumbent is not necessarily proven optimal if the solver stops early. Solver tolerances and correct model formulation matter. This is an educational and analytical prototype.

## Suggested GitHub topics
`linear-programming`, `integer-programming`, `mixed-integer-programming`, `optimization`, `operations-research`, `scipy`, `streamlit`, `linear-optimization`, `mathematical-optimization`, `decision-support`
