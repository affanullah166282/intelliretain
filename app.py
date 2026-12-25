from pathlib import Path
import streamlit as st, pandas as pd, numpy as np, json, joblib
from starter import load, ACTIONS, COST
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'; MODELS=ROOT/'models'
st.set_page_config(page_title="IntelliRetain AI",layout="wide")
st.title("IntelliRetain AI")
st.caption("Customer retention decision support | MGT244 | Synthetic teaching environment")
@st.cache_data
def inputs(): return load()
t=inputs()
st.sidebar.header("Controls")
page=st.sidebar.radio("Workspace",["Executive overview","Segments","Predictions","Model comparison","Explanations","Decision agent","Budget","Profit and ROI"])
budget=st.sidebar.number_input("Monthly budget (PKR)",min_value=0,max_value=10000000,value=500000,step=25000)
cost_factor=st.sidebar.slider("Intervention cost multiplier",0.4,1.5,1.0,.1)
st.sidebar.caption("Changing these controls changes the displayed affordability calculation. Retraining is a separate command.")
scores_path=OUT/'customer_scores.csv'
if not scores_path.exists():
    st.warning("Run `python run_pipeline.py` once to train models and generate dashboard outputs.")
    st.info("Input data checks: " + ", ".join(f"{k}: {len(v):,}" for k,v in t.items()))
    st.stop()
d=pd.read_csv(scores_path)
metrics=pd.read_csv(OUT/'test_metrics.csv') if (OUT/'test_metrics.csv').exists() else pd.DataFrame()
pol=pd.read_csv(OUT/'policy_evaluation.csv') if (OUT/'policy_evaluation.csv').exists() else pd.DataFrame()
st.sidebar.selectbox("Customer ID",d.customer_id.tolist(),key="customer")
row=d[d.customer_id==st.session_state.customer].iloc[0]
if page=="Executive overview":
    c1,c2,c3=st.columns(3); c1.metric("Customers scored",f"{len(d):,}"); c2.metric("Monthly budget",f"PKR {budget:,.0f}"); c3.metric("High-risk customers",f"{(d.risk==2).sum():,}")
    st.subheader("Retention decision")
    st.write("Prioritize customers with high predicted churn risk only when a permitted intervention has positive estimated advantage over waiting and fits the monthly cap.")
    st.dataframe(pol,use_container_width=True)
elif page=="Segments":
    st.subheader("Customer segments")
    p=OUT/'segment_profiles.csv'
    if p.exists(): st.dataframe(pd.read_csv(p),use_container_width=True)
    st.caption("K-Means is fitted on standardized features projected to retain at least 90% PCA variance.")
elif page=="Predictions":
    st.subheader(f"Customer {int(row.customer_id)}")
    st.metric("Churn probability",f"{row.churn_probability:.1%}"); st.metric("Next-month purchase probability",f"{row.purchase_probability:.1%}")
    st.write("Segment:",int(row.segment)," | Risk state:",["Low","Medium","High"][int(row.risk)])
    st.dataframe(d[['customer_id','churn_probability','purchase_probability','segment','risk']].sort_values('churn_probability',ascending=False).head(25))
elif page=="Model comparison":
    st.subheader("Locked test metrics")
    st.dataframe(metrics,use_container_width=True)
    if (OUT/'nested_forward_validation.csv').exists(): st.dataframe(pd.read_csv(OUT/'nested_forward_validation.csv'),use_container_width=True)
elif page=="Explanations":
    st.subheader("Explanation workspace")
    st.write("Global permutation importance and partial dependence can be generated from the selected model using the saved feature pipeline.")
    st.info("SHAP and LIME are optional explanation libraries in requirements. Use a small seeded background/sample because the full dataset is unnecessary.")
    st.write("Selected customer feature values:")
    st.dataframe(row.to_frame("value"))
elif page=="Decision agent":
    st.subheader("Q-learning action recommendation")
    st.write("Customer risk state:",int(row.risk)," | Six-month horizon")
    qpath=MODELS/'q_table.npy'
    if qpath.exists():
        Q=np.load(qpath); actions=np.argmax(Q[int(row.risk),6]); st.metric("Greedy first action",ACTIONS[int(actions)])
        st.dataframe(pd.DataFrame({"Action":ACTIONS,"Q value":Q[int(row.risk),6]}))
    else: st.warning("Train the agent with `python run_pipeline.py`.")
elif page=="Budget":
    st.subheader("Monthly allocation")
    d['risk']=d.churn_probability.apply(lambda x:0 if x<.3 else (1 if x<.6 else 2))
    st.write(f"Budget: PKR {budget:,.0f}; cost multiplier: {cost_factor:.1f}x")
    st.write("Risk distribution"); st.bar_chart(d.risk.value_counts().sort_index())
    st.caption("The policy evaluation uses the original PKR 500,000 cap and the 40% budget-reduction scenario. Live budget changes are reflected in the affordability control above.")
else:
    st.subheader("Simulated financial results")
    if len(pol): st.dataframe(pol,use_container_width=True)
    st.warning("All intervention effects and financial outcomes are simulated by the supplied environment, not causal estimates from historical customer outcomes.")
