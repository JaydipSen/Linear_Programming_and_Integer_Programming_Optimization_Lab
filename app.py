import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.optimize import linprog, milp, Bounds, LinearConstraint

st.set_page_config(page_title="LP & Integer Programming Lab", page_icon="📊", layout="wide")
st.title("📊 Linear & Integer Programming Optimization Lab")
st.write("Build and solve LP, pure Integer Programming (IP), and Mixed-Integer Linear Programming (MILP) models. Configure variables, objective, constraints, bounds and domains, then inspect solution quality and solver diagnostics.")
st.info("Educational optimization workbench. Results are only as reliable as the mathematical model and data entered.")

with st.sidebar:
    st.header("Model configuration")
    model = st.radio("Model type", ["Linear Programming (LP)", "Integer Programming (IP)", "Mixed-Integer Linear Programming (MILP)"])
    sense = st.radio("Objective", ["Maximize", "Minimize"], horizontal=True)
    nv = int(st.number_input("Number of variables", 1, 20, 2))
    nc = int(st.number_input("Number of constraints", 1, 30, 3))

vars_ = [f"x{i+1}" for i in range(nv)]
cons_ = [f"C{i+1}" for i in range(nc)]
st.header("1. Objective function")
st.caption("Enter the coefficient of each decision variable.")
obj0 = pd.DataFrame({"Variable": vars_, "Coefficient": [3.0 if i == 0 else 5.0 for i in range(nv)]})
obj = st.data_editor(obj0, hide_index=True, num_rows="fixed", use_container_width=True,
    column_config={"Variable": st.column_config.TextColumn(disabled=True),
                   "Coefficient": st.column_config.NumberColumn(step=0.1, format="%.4f")},
    key=f"obj{nv}")
st.header("2. Variable domains and bounds")
if model.startswith("Linear"):
    default_domain = "Continuous"
elif model.startswith("Integer"):
    default_domain = "Integer"
else:
    default_domain = "Integer"
b0 = pd.DataFrame({"Variable": vars_, "Domain": [default_domain]*nv,
                   "Lower bound": [0.0]*nv, "Upper bound": [1.0 if default_domain=="Binary" else None]*nv})
bounds_df = st.data_editor(b0, hide_index=True, num_rows="fixed", use_container_width=True,
    column_config={"Variable": st.column_config.TextColumn(disabled=True),
                   "Domain": st.column_config.SelectboxColumn(options=["Continuous","Integer","Binary"]),
                   "Lower bound": st.column_config.NumberColumn(step=1.0),
                   "Upper bound": st.column_config.NumberColumn(step=1.0)},
    key=f"bounds{nv}{model}")
st.caption("Binary variables are restricted to 0 or 1. Blank bounds mean unbounded on that side.")

st.header("3. Constraints")
rows=[]
for i in range(nc):
    d={"Constraint":cons_[i]}
    d.update({v:1.0 for v in vars_})
    d.update({"Relation":"<=", "RHS":10.0})
    rows.append(d)
c0=pd.DataFrame(rows, columns=["Constraint"]+vars_+["Relation","RHS"])
cfg={"Constraint":st.column_config.TextColumn(disabled=True),
     "Relation":st.column_config.SelectboxColumn(options=["<=",">=","="]),
     "RHS":st.column_config.NumberColumn(step=1.0,format="%.4f")}
for v in vars_: cfg[v]=st.column_config.NumberColumn(step=0.1,format="%.4f")
cdf=st.data_editor(c0,hide_index=True,num_rows="fixed",use_container_width=True,
                   column_config=cfg,key=f"constraints{nv}{nc}")

with st.expander("Modeling example: product mix"):
    st.markdown("Maximize **3x1 + 5x2**, subject to **2x1 + x2 ≤ 10**, **x1 + 2x2 ≤ 8**, and **x1, x2 ≥ 0**. Try it as an LP, then change both variable domains to Integer to see the effect of indivisibility.")

errors=[]
try: c=np.array([float(obj.loc[i,"Coefficient"]) for i in range(nv)])
except: c=np.zeros(nv); errors.append("Objective coefficients must be numeric.")
try:
    A=np.array([[float(cdf.loc[i,v]) for v in vars_] for i in range(nc)])
    rhs=np.array([float(cdf.loc[i,"RHS"]) for i in range(nc)])
    rel=[str(cdf.loc[i,"Relation"]) for i in range(nc)]
except: A=np.zeros((nc,nv)); rhs=np.zeros(nc); rel=["<="]*nc; errors.append("Constraint coefficients and RHS must be numeric.")

lo=[]; hi=[]; domains=[]
for i in range(nv):
    try:
        d=str(bounds_df.loc[i,"Domain"])
        l=bounds_df.loc[i,"Lower bound"]; u=bounds_df.loc[i,"Upper bound"]
        l=None if pd.isna(l) else float(l); u=None if pd.isna(u) else float(u)
        if d=="Binary":
            l=0 if l is None else max(0,l); u=1 if u is None else min(1,u)
        if l is not None and u is not None and l>u: errors.append(f"Lower bound exceeds upper bound for {vars_[i]}.")
        lo.append(-np.inf if l is None else l); hi.append(np.inf if u is None else u); domains.append(d)
    except:
        lo.append(0); hi.append(np.inf); domains.append("Continuous"); errors.append(f"Check bounds/domain for {vars_[i]}.")
if model.startswith("Linear") and any(d!="Continuous" for d in domains): errors.append("LP requires all variables to be Continuous.")
if model.startswith("Integer") and any(d=="Continuous" for d in domains): errors.append("Pure IP requires every variable to be Integer or Binary. Choose MILP for mixed domains.")
if not np.isfinite(c).all() or not np.isfinite(A).all() or not np.isfinite(rhs).all(): errors.append("All coefficients and RHS values must be finite.")

st.header("4. Solve")
if errors:
    for e in dict.fromkeys(errors): st.error(e)
else:
    if st.button("🚀 Solve optimization model", type="primary", use_container_width=True):
        try:
            cs=c.copy() if sense=="Minimize" else -c.copy()
            if model.startswith("Linear"):
                aub=[]; bub=[]; aeq=[]; beq=[]; ubmap=[]; eqmap=[]
                for i,r in enumerate(rel):
                    if r=="<=": aub.append(A[i]); bub.append(rhs[i]); ubmap.append((i,1))
                    elif r==">=": aub.append(-A[i]); bub.append(-rhs[i]); ubmap.append((i,-1))
                    else: aeq.append(A[i]); beq.append(rhs[i]); eqmap.append(i)
                result=linprog(cs,A_ub=np.array(aub) if aub else None,b_ub=np.array(bub) if bub else None,
                    A_eq=np.array(aeq) if aeq else None,b_eq=np.array(beq) if beq else None,
                    bounds=list(zip(lo,hi)),method="highs")
                solver="LP"
            else:
                integ=np.array([0 if d=="Continuous" else 1 for d in domains])
                cl=[]; cu=[]
                for i,r in enumerate(rel):
                    if r=="<=": cl.append(-np.inf); cu.append(rhs[i])
                    elif r==">=": cl.append(rhs[i]); cu.append(np.inf)
                    else: cl.append(rhs[i]); cu.append(rhs[i])
                result=milp(c=cs,integrality=integ,bounds=Bounds(lo,hi),
                    constraints=LinearConstraint(A,np.array(cl),np.array(cu)))
                solver="MILP"
            st.session_state["lp_result"]={"success":bool(result.success),"status":int(result.status),
                "message":str(result.message),"x":None if result.x is None else result.x.tolist(),
                "solver":solver,"mip_gap":getattr(result,"mip_gap",None),
                "nodes":getattr(result,"mip_node_count",None)}
            st.session_state["lp_model"]={"c":c.tolist(),"A":A.tolist(),"rhs":rhs.tolist(),"rel":rel,
                "vars":vars_,"cons":cons_,"lo":lo,"hi":hi,"domains":domains,"sense":sense}
        except Exception as ex: st.error(f"Solver error: {ex}")

if "lp_result" in st.session_state and "lp_model" in st.session_state:
    r=st.session_state["lp_result"]; m=st.session_state["lp_model"]
    st.header("5. Solution and reports")
    st.write("**Solver status:**",r["message"])
    if r["x"] is None:
        if r["status"]==2: st.error("Infeasible: no assignment satisfies all constraints and bounds.")
        elif r["status"]==3: st.warning("Unbounded: the objective can improve without a finite limit.")
        else: st.warning("No solution returned. Review the formulation and solver status.")
    else:
        x=np.array(r["x"]); c=np.array(m["c"]); A=np.array(m["A"]); lhs=A@x
        z=float(c@x)
        a,b,d=st.columns(3); a.metric("Objective value",f"{z:,.6g}"); b.metric("Variables",len(x)); d.metric("Solver",r["solver"])
        if not r["success"]: st.warning("A feasible incumbent may have been returned, but optimality was not certified.")
        sol=pd.DataFrame({"Variable":m["vars"],"Optimal value":x,"Domain":m["domains"],"Lower bound":m["lo"],"Upper bound":m["hi"]})
        st.subheader("Optimal decision variables"); st.dataframe(sol,hide_index=True,use_container_width=True)
        st.download_button("Download solution CSV",sol.to_csv(index=False).encode(),"solution.csv","text/csv")
        report=[]
        for i,(name,rel_,bval,val) in enumerate(zip(m["cons"],m["rel"],m["rhs"],lhs)):
            slack=(bval-val) if rel_=="<=" else ((val-bval) if rel_==">=" else abs(val-bval))
            ok=(val<=bval+1e-7) if rel_=="<=" else ((val>=bval-1e-7) if rel_==">=" else abs(val-bval)<=1e-7)
            report.append({"Constraint":name,"LHS":val,"Relation":rel_,"RHS":bval,"Slack / surplus":slack,"Satisfied":"Yes" if ok else "No"})
        rdf=pd.DataFrame(report)
        st.subheader("Constraint utilization, slack / surplus and feasibility"); st.dataframe(rdf,hide_index=True,use_container_width=True)
        st.download_button("Download constraint report CSV",rdf.to_csv(index=False).encode(),"constraint_report.csv","text/csv")
        contrib=pd.DataFrame({"Variable":m["vars"],"Coefficient":c,"Value":x,"Objective contribution":c*x})
        st.subheader("Objective contribution by variable"); st.dataframe(contrib,hide_index=True,use_container_width=True)
        if r["solver"]=="MILP":
            p,q=st.columns(2)
            p.metric("Reported MIP gap","Not reported" if r["mip_gap"] is None else f"{r['mip_gap']:.4%}")
            q.metric("Branch-and-bound nodes","Not reported" if r["nodes"] is None else str(r["nodes"]))
            st.caption("A zero MIP gap generally indicates proof of optimality within solver tolerances.")
        if len(x)==2 and np.all(np.array(m["lo"])>=0) and np.all(np.isfinite(m["hi"])):
            st.subheader("Two-variable constraint visualization")
            xmax=max(float(m["hi"][0]),float(x[0])*1.2,1); ymax=max(float(m["hi"][1]),float(x[1])*1.2,1)
            xx=np.linspace(0,xmax,150); fig=go.Figure()
            for i,(name,rel_,bval) in enumerate(zip(m["cons"],m["rel"],m["rhs"])):
                if abs(A[i,1])>1e-12:
                    yy=(bval-A[i,0]*xx)/A[i,1]
                    fig.add_trace(go.Scatter(x=xx,y=yy,mode="lines",name=f"{name} boundary ({rel_} {bval:g})"))
                elif abs(A[i,0])>1e-12: fig.add_vline(x=bval/A[i,0],line_dash="dash",annotation_text=name)
            fig.add_trace(go.Scatter(x=[x[0]],y=[x[1]],mode="markers+text",text=["Solution"],textposition="top center",marker=dict(size=14,symbol="star"),name="Solution"))
            fig.update_layout(xaxis_title=m["vars"][0],yaxis_title=m["vars"][1],xaxis_range=[0,xmax],yaxis_range=[0,ymax],height=450)
            st.plotly_chart(fig,use_container_width=True)
            st.caption("Constraint boundaries and solution are shown; the feasible region is not shaded.")
        with st.expander("Mathematical formulation"):
            st.write(f"Objective ({m['sense'].lower()}): "+" + ".join(f"({c[i]:g}){m['vars'][i]}" for i in range(len(c))))
            for i,row in enumerate(A):
                st.write(f"{m['cons'][i]}: "+" + ".join(f"({row[j]:g}){m['vars'][j]}" for j in range(len(x)))+f" {m['rel'][i]} {m['rhs'][i]:g}")
            for i,v in enumerate(m["vars"]): st.write(f"{v}: bounds [{m['lo'][i]}, {m['hi'][i]}], domain {m['domains'][i]}")

with st.expander("Solver methods, interpretation and limitations"):
    st.markdown("""
    - **LP:** SciPy `linprog` with the HiGHS method.
    - **IP/MILP:** SciPy `milp`, using integer flags, variable bounds and linear constraints.
    - **Optimal:** solver has certified an optimum. **Infeasible:** no feasible point. **Unbounded:** objective can improve indefinitely. A time/solver limit may leave an incumbent without proof.
    - Constraint slack for ≤ is RHS − LHS; surplus for ≥ is LHS − RHS. Equality deviation is shown as an absolute difference.
    - This app supports linear objectives and linear constraints only. It does not directly solve nonlinear, quadratic, stochastic or multi-objective models.
    - LP dual values are not presented as MILP shadow prices. Big-M formulations for logical constraints must be designed carefully by the modeler.
    - Numerical tolerances can create tiny residuals. Validate model structure, units, bounds and assumptions before operational use.
    """)
st.caption("Built with Streamlit, NumPy, pandas, SciPy and Plotly.")
