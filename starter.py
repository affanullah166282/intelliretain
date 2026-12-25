from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
COUNTS=dict(customers=5000,behavior=120000,transactions=75000,products=500,interventions=40000,complaints=8000)
def load():
    tables={k:pd.read_csv(ROOT/'data'/f'{k}.csv') for k in COUNTS}
    for k,d in tables.items():
        assert len(d)==COUNTS[k], k
        if 'customer_id' in d:
            assert d.customer_id.isin(tables['customers'].customer_id).all()
        if 'month' in d:
            assert d.month.between(1,24).all()
        if 'event_id' in d:
            assert d.event_id.is_unique
    assert tables['customers'].customer_id.is_unique and tables['products'].product_id.is_unique
    assert tables['transactions'].product_id.isin(tables['products'].product_id).all()
    assert not tables['behavior'].duplicated(['customer_id','month']).any()
    return tables

ACTIONS=['wait','email','sms','voucher','loyalty','call']
COST=np.array([0,10,25,500,750,1000])
EFFECT=np.array([0,.04,.07,.27,.34,.42])
def simulate(risk,action,rng,cost_factor=1):
    """One synthetic month. risk=0/1/2 for low/medium/high. Returns next risk, net PKR."""
    p=[.1,.35,.7][risk]
    uplift=EFFECT[action]*[.1,.65,1][risk]
    draw=rng.random()
    saved=p*(1-uplift)<=draw<p
    next_risk=2 if draw<p*(1-uplift) else max(0,risk-1)
    return next_risk, 4500*int(saved)-COST[action]*cost_factor

if __name__=='__main__':
    tables=load()
    print('Input checks passed:',sum(map(len,tables.values())))
