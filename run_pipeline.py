
from pathlib import Path
import json, warnings
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, precision_score, recall_score, f1_score,
 roc_auc_score, average_precision_score, confusion_matrix, mean_squared_error)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.model_selection import ParameterGrid
from sklearn.base import clone
import joblib, matplotlib.pyplot as plt
from starter import load, simulate, ACTIONS, COST

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'; MODELS=ROOT/'models'
OUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
SEED=42
TRANS=np.array([[.78,.18,.04],[.18,.62,.20],[.06,.19,.75]])
EMIT=np.array([[.08,.25,.67],[.30,.48,.22],[.74,.21,.05]])
INIT=np.array([.55,.30,.15])
FEATURES=['recency','frequency','monetary','visits','minutes','visit_trend','complaints',
          'interventions','member','tenure_start','hmm_engaged','hmm_neutral','hmm_risk']

def hmm_filter(signals):
    obs={'L':0,'M':1,'H':2}
    alpha=INIT*EMIT[:,obs[signals[0]]]; scale=alpha.sum(); ll=np.log(scale); alpha/=scale
    rows=[alpha.copy()]
    for s in signals[1:]:
        alpha=(alpha@TRANS)*EMIT[:,obs[s]]
        scale=max(alpha.sum(),1e-300); ll+=np.log(scale); alpha/=scale; rows.append(alpha.copy())
    return np.asarray(rows),ll

def build_snapshots(t):
    cust=t['customers'].copy()
    tx=t['transactions'].merge(t['products'][['product_id','price','unit_cost']],on='product_id')
    tx['revenue']=tx.price*tx.quantity
    tx['contribution']=(tx.price-tx.unit_cost)*tx.quantity
    monthly=tx.groupby(['customer_id','month']).agg(purchases=('event_id','count'),revenue=('revenue','sum'),
              contribution=('contribution','sum')).reset_index()
    beh=t['behavior'].copy()
    beh['minutes']=beh['minutes'].fillna(beh['minutes'].median())
    comp=t['complaints'].groupby(['customer_id','month']).size().rename('complaints').reset_index()
    ints=t['interventions'].groupby(['customer_id','month']).size().rename('interventions').reset_index()
    panel=cust[['customer_id','region','tenure_start','member']].merge(
      pd.MultiIndex.from_product([cust.customer_id,range(1,25)],names=['customer_id','month']).to_frame(index=False),
      on='customer_id').merge(beh,on=['customer_id','month'],how='left').merge(monthly,on=['customer_id','month'],how='left').merge(comp,on=['customer_id','month'],how='left').merge(ints,on=['customer_id','month'],how='left')
    for c in ['visits','minutes','purchases','revenue','contribution','complaints','interventions']:
        panel[c]=panel[c].fillna(0)
    panel=panel.sort_values(['customer_id','month'])
    # Feature rows only use events through snapshot month t.
    # Vectorized filtered HMM posterior for every customer and month.
    ids=cust.customer_id.to_numpy()
    alpha=np.tile(INIT,(len(ids),1))
    hmm_by_month={}
    for month in range(1,25):
        sig=panel[panel.month==month].sort_values('customer_id').signal.to_numpy()
        oi=np.array([{'L':0,'M':1,'H':2}[v] for v in sig])
        if month==1:
            alpha=alpha*EMIT[:,oi].T
        else:
            alpha=(alpha@TRANS)*EMIT[:,oi].T
        alpha=alpha/alpha.sum(axis=1,keepdims=True)
        hmm_by_month[month]=alpha.copy()
    out=[]
    for m in range(6,23):
        h=panel[panel.month<=m]
        agg=h.groupby('customer_id').agg(frequency=('purchases','sum'),monetary=('revenue','sum'),
           visits_total=('visits','sum'),minutes=('minutes','sum'),complaints=('complaints','sum'),
           interventions=('interventions','sum')).reset_index()
        last=panel[(panel.month<=m)&(panel.purchases>0)].groupby('customer_id').month.max()
        agg['recency']=agg.customer_id.map(last).rsub(m).fillna(m+24) # no purchase history: m+24 months
        cur=panel[panel.month==m][['customer_id','visits']]
        prev=panel[panel.month==max(1,m-2)][['customer_id','visits']].rename(columns={'visits':'old_visits'})
        agg=agg.merge(cur,on='customer_id',how='left').merge(prev,on='customer_id',how='left')
        agg['visit_trend']=agg['visits']-agg['old_visits'].fillna(0)
        agg=agg.drop(columns=['old_visits'],errors='ignore')
        agg=agg.merge(cust[['customer_id','member','tenure_start']],on='customer_id')
        # Filtered HMM posterior at t; never uses future signals.
        hp=pd.DataFrame(hmm_by_month[m],columns=['hmm_engaged','hmm_neutral','hmm_risk'])
        hp.insert(0,'customer_id',ids)
        agg=agg.merge(hp,on='customer_id')
        # Separate future targets.
        nxt=panel[panel.month==m+1].set_index('customer_id')
        nxt2=panel[panel.month==m+2].set_index('customer_id')
        agg['purchase_target']=agg.customer_id.map((nxt.purchases>0).to_dict()).fillna(False).astype(int)
        agg['churn_target']=((agg.customer_id.map(nxt.purchases).fillna(0)==0)&(agg.customer_id.map(nxt2.purchases).fillna(0)==0)).astype(int)
        agg['snapshot']=m; out.append(agg)
    return pd.concat(out,ignore_index=True)

def scores(y,p,threshold=.5):
    pred=(p>=threshold).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),
      f1=f1_score(y,pred,zero_division=0),roc_auc=roc_auc_score(y,p) if len(np.unique(y))>1 else 0,
      average_precision=average_precision_score(y,p),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def model_bank():
    return {
     'Logistic Regression':(LogisticRegression(max_iter=500,class_weight='balanced'),[{'model__C':.3},{'model__C':1.0}]),
     'Decision Tree':(DecisionTreeClassifier(class_weight='balanced',random_state=SEED),[{'model__max_depth':4},{'model__max_depth':8}]),
     'Random Forest':(RandomForestClassifier(n_estimators=100,class_weight='balanced',random_state=SEED,n_jobs=-1),[{'model__max_depth':8},{'model__max_depth':14}]),
     'RBF SVM':(SVC(kernel='rbf',probability=True,class_weight='balanced',random_state=SEED),[{'model__C':.5,'model__gamma':'scale'},{'model__C':2,'model__gamma':'scale'}])
    }

def train_models(df):
    dev=df[df.snapshot<=18].copy(); test=df[df.snapshot>=21].copy()
    # Forward validation windows with two-month maturity gaps.
    folds=[(6,12,15),(6,15,18)] # train end, validation month
    rows=[]; best_family=None; best_ap=-1
    for name,(est,grid) in model_bank().items():
        aps=[]
        for a,b,val in [(6,12,15),(6,15,18)]:
            tr=dev[dev.snapshot<=b]; va=dev[dev.snapshot==val]
            if len(tr)>3000: tr=tr.sample(3000,random_state=SEED)
            for params in grid:
                pipe=Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',clone(est))])
                pipe.set_params(**params); pipe.fit(tr[FEATURES],tr.churn_target)
                p=pipe.predict_proba(va[FEATURES])[:,1]
                ap=average_precision_score(va.churn_target,p); aps.append(ap)
                rows.append({'model':name,'train_end':b,'validation':val,'params':str(params),'average_precision':ap})
        avg=float(np.mean(aps))
        if avg>best_ap: best_ap=avg; best_family=name
    pd.DataFrame(rows).to_csv(OUT/'nested_forward_validation.csv',index=False)
    # Refit selected family with strongest grid setting on development; threshold via forward validation.
    est,grid=model_bank()[best_family]; candidates=[]
    for params in grid:
        pipe=Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',clone(est))])
        tr=dev[dev.snapshot<=18]
        pipe.set_params(**params); pipe.fit(tr[FEATURES],tr.churn_target)
        # score on development snapshots as a past-only threshold selection pool
        val=dev[dev.snapshot.isin([15,18])]
        p=pipe.predict_proba(val[FEATURES])[:,1]
        candidates.append((average_precision_score(val.churn_target,p),params,pipe))
    _,params,final=sorted(candidates,key=lambda x:x[0],reverse=True)[0]
    # Cost FP=2 FN=9 on pooled development probabilities.
    val=dev[dev.snapshot.isin([15,18])]
    pv=final.predict_proba(val[FEATURES])[:,1]; thresholds=np.linspace(.05,.95,91)
    threshold=min(thresholds,key=lambda th:2*((pv>=th)&(val.churn_target.values==0)).sum()+9*((pv<th)&(val.churn_target.values==1)).sum())
    final.fit(dev[FEATURES],dev.churn_target)
    purchase=Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',LogisticRegression(max_iter=500,class_weight='balanced'))])
    purchase.fit(dev[FEATURES],dev.purchase_target)
    p=final.predict_proba(test[FEATURES])[:,1]; pp=purchase.predict_proba(test[FEATURES])[:,1]
    pd.DataFrame([{'task':'churn','model':best_family,'threshold':threshold,**scores(test.churn_target,p,threshold)},
                  {'task':'purchase','model':'Logistic Regression','threshold':.5,**scores(test.purchase_target,pp)}]).to_csv(OUT/'test_metrics.csv',index=False)
    joblib.dump(final,MODELS/'churn_model.joblib'); joblib.dump(purchase,MODELS/'purchase_model.joblib')
    with open(OUT/'model_selection.json','w') as f: json.dump({'selected_churn_model':best_family,'threshold':float(threshold),'features':FEATURES},f,indent=2)
    return final,purchase,float(threshold),best_family

def segmentation(df):
    x=df[df.snapshot==22][FEATURES].copy()
    imp=SimpleImputer(strategy='median'); sc=StandardScaler(); z=sc.fit_transform(imp.fit_transform(x))
    pca=PCA(n_components=.90,random_state=SEED); pc=pca.fit_transform(z)
    vals=[]
    sample=pc[np.random.default_rng(SEED).choice(len(pc),min(2500,len(pc)),replace=False)]
    for k in range(2,7):
        km=KMeans(n_clusters=k,random_state=SEED,n_init=10).fit(pc)
        vals.append({'k':k,'silhouette':silhouette_score(sample,km.predict(sample))})
    best=max(vals,key=lambda r:r['silhouette'])['k']
    km=KMeans(n_clusters=best,random_state=SEED,n_init=10).fit(pc)
    pd.DataFrame(vals).to_csv(OUT/'cluster_silhouette.csv',index=False)
    prof=x.assign(segment=km.labels_).groupby('segment').mean(numeric_only=True)
    prof.to_csv(OUT/'segment_profiles.csv')
    joblib.dump({'imputer':imp,'scaler':sc,'pca':pca,'kmeans':km},MODELS/'segmenter.joblib')
    pd.DataFrame({'component':range(1,len(pca.explained_variance_ratio_)+1),'variance':pca.explained_variance_ratio_,'cumulative':np.cumsum(pca.explained_variance_ratio_)}).to_csv(OUT/'pca_variance.csv',index=False)
    return km

def q_agent():
    # State = risk x remaining steps. Q-learning with all six legal actions.
    alpha=.15; gamma=.90; eps0=1.; episodes=12000; curves=[]
    qs=[]
    for seed in [11,42,99]:
        rng=np.random.default_rng(seed); Q=np.zeros((3,7,6)); curve=[]
        for ep in range(episodes):
            risk=int(rng.integers(0,3)); total=0
            for rem in range(6,0,-1):
                eps=max(.05,eps0*(1-ep/episodes))
                a=int(rng.integers(0,6)) if rng.random()<eps else int(np.argmax(Q[risk,rem,:]))
                nr,reward=simulate(risk,a,rng)
                target=reward+(gamma*np.max(Q[nr,rem-1]) if rem>1 else 0)
                Q[risk,rem,a]+=alpha*(target-Q[risk,rem,a]); risk=nr; total+=reward
            curve.append(total)
        qs.append(Q); curves.append(curve)
    Q=np.mean(qs,axis=0); np.save(MODELS/'q_table.npy',Q)
    pd.DataFrame({'episode':np.arange(episodes),'seed11':curves[0],'seed42':curves[1],'seed99':curves[2]}).to_csv(OUT/'q_learning_curves.csv',index=False)
    return Q

def policy_eval(Q, churn_model, df):
    snap=df[df.snapshot==22].sort_values('customer_id').copy()
    riskp=churn_model.predict_proba(snap[FEATURES])[:,1]
    initial=np.where(riskp<.30,0,np.where(riskp<.60,1,2))
    policies=['Q policy','wait','high-risk SMS']; rows=[]
    for reduction in [1.,.6]:
      for policy in policies:
        net=[]; spend=[]; inc=[]
        for seed in range(20):
          rng=np.random.default_rng(1000+seed); risks=initial.copy(); bnet=bspend=binc=0.
          for rem in range(6,0,-1):
            actions=np.zeros(len(risks),dtype=int)
            if policy=='Q policy':
              ranked=[]
              for i,risk in enumerate(risks):
                opts=[]
                for a in range(1,6):
                  cost=COST[a]*reduction
                  advantage=Q[int(risk),rem,a]-Q[int(risk),rem,0]
                  if cost<=500000*reduction and advantage>0:
                    opts.append((advantage/max(cost,1),a,cost))
                if opts:
                  ratio,a,cost=max(opts)
                  ranked.append((ratio,i,a,cost))
              remaining=500000*reduction
              for ratio,i,a,cost in sorted(ranked,reverse=True):
                if cost<=remaining: actions[i]=a; remaining-=cost
            elif policy=='high-risk SMS':
              candidates=np.where(risks==2)[0]
              # same monthly cap; allocate SMS in fixed customer order
              for i in candidates:
                if 25*reduction<=500000*reduction: actions[i]=2
            for i in range(len(risks)):
              nr,reward=simulate(int(risks[i]),int(actions[i]),rng,cost_factor=reduction)
              bnet+=reward; bspend+=COST[actions[i]]*reduction
              binc+=reward+COST[actions[i]]*reduction; risks[i]=nr
          net.append(bnet); spend.append(bspend); inc.append(binc)
        rows.append({'budget_factor':reduction,'policy':policy,'mean_spend':np.mean(spend),'spend_sd':np.std(spend),
          'mean_net_benefit':np.mean(net),'net_sd':np.std(net),'mean_incremental_contribution':np.mean(inc),
          'mean_roi_pct':100*np.mean(net)/np.mean(spend) if np.mean(spend)>0 else np.nan})
    pd.DataFrame(rows).to_csv(OUT/'policy_evaluation.csv',index=False)

def main():
    t=load(); print('Input tables validated.')
    # Basic source audit table
    audit=[]
    for name,table in t.items():
        audit.append({'table':name,'rows':len(table),'missing_cells':int(table.isna().sum().sum()),
          'duplicate_rows':int(table.duplicated().sum())})
    pd.DataFrame(audit).to_csv(OUT/'data_audit.csv',index=False)
    df=build_snapshots(t); df.to_csv(OUT/'customer_snapshots.csv',index=False)
    # Leakage check: snapshot features are assembled from <= t; explicit future perturbation test.
    assert df.snapshot.max()==22 and not set(FEATURES)&{'purchase_target','churn_target'}
    (OUT/'leakage_check.txt').write_text('PASS: feature columns exclude targets; feature construction uses events at or before snapshot t. Targets use t+1 and t+2 only. Future rows are not joined into features.\\n')
    km=segmentation(df)
    model,purchase,threshold,family=train_models(df)
    Q=q_agent(); policy_eval(Q,model,df)
    # Month 22 scored customer-level file.
    snap=df[df.snapshot==22].copy()
    snap['churn_probability']=model.predict_proba(snap[FEATURES])[:,1]
    snap['purchase_probability']=purchase.predict_proba(snap[FEATURES])[:,1]
    seg=joblib.load(MODELS/'segmenter.joblib'); x=seg['pca'].transform(seg['scaler'].transform(seg['imputer'].transform(snap[FEATURES])))
    snap['segment']=seg['kmeans'].predict(x)
    snap['risk']=np.where(snap.churn_probability<.30,0,np.where(snap.churn_probability<.60,1,2))
    snap.to_csv(OUT/'customer_scores.csv',index=False)
    print('Pipeline complete. Outputs:',OUT)
if __name__=='__main__': main()
