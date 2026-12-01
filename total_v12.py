"""Symmetric scoring features; no markets, no future data, same-day isolation."""
import numpy as np
import pandas as pd
from margin_v11 import State,apply,features as mf
from dataclasses import dataclass,field
@dataclass
class Recent:
 rows:list=field(default_factory=list)
 last:int=-99
 def add(self,g,x,y):
  poss=g.poss; self.rows.append((getattr(g,'score_'+x)/poss*100,getattr(g,'score_'+y)/poss*100,poss*40/(40+5*g.num_ot),abs(g.margin)))
  self.last=g.day_num
 def snap(self):
  r=np.array(self.rows[-5:]).reshape(-1,4); return (r.sum(axis=0)+3*np.array([101,101,69,12]))/(len(r)+3)
def features(a,b,ra,rb,v,d,p=2):
 A,B=a.snap(p),b.snap(p); x,y=ra.snap(),rb.snap(); n=min(a.n,b.n); off=A['off']+B['off']; de=A['def']+B['def']; pace=(A['pace']+B['pace'])/2; net=abs((A['off']-A['def'])-(B['off']-B['def']))
 f=dict(neutral=int(v==0),n=n,day=d,pace=pace,pace_gap=abs(A['pace']-B['pace']),slow_pace=min(A['pace'],B['pace']),off=off,de=de,net_gap=net,off_gap=abs(A['off']-B['off']),def_gap=abs(A['def']-B['def']),pace_eff=pace*(off+de-202)/100,pace_net=pace*net/100,net_sq=net**2/100,sos=A['sos']+B['sos'],recent_off=x[0]+y[0],recent_def=x[1]+y[1],recent_pace=(x[2]+y[2])/2,recent_margin=x[3]+y[3],rest_min=min(10,d-ra.last,d-rb.last),rest_gap=min(10,abs(ra.last-rb.last)),early=1/(1+n/5))
 for k in ('efg','tov','orb','ftr','deftov','deforb','defefg','defftr'):f[k]=A[k]+B[k]
 for o,defn in [('efg','defefg'),('tov','deftov'),('orb','deforb'),('ftr','defftr')]:f[o+'_cross']=A[o]*B[defn]+B[o]*A[defn]
 return f
def build(games,p=2,emit=True):
 rows=[]
 for season,sg in games.groupby('season',sort=True):
  states={}; recent={}
  for d,group in sg.groupby('day_num',sort=True):
   pending=[]
   for g in group.itertuples(index=False):
    a=states.setdefault(g.team_a,State()); b=states.setdefault(g.team_b,State()); ra=recent.setdefault(g.team_a,Recent()); rb=recent.setdefault(g.team_b,Recent())
    if emit: rows.append(dict(season=season,day_num=d,team_a=g.team_a,team_b=g.team_b,total=g.total,margin=g.margin,actual_pace=g.poss*40/(40+5*g.num_ot),actual_eff=g.total/g.poss*100,**features(a,b,ra,rb,g.venue_a,d,p),**{'m_'+k:v for k,v in mf(a,b,g.venue_a,d,p).items()}))
    pending.append((g,a,b,ra,rb,a.snap(p),b.snap(p)))
   for g,a,b,ra,rb,ap,bp in pending:apply(g,a,b,ap,bp,p);ra.add(g,'a','b');rb.add(g,'b','a')
 return pd.DataFrame(rows) if emit else (states,recent)
def calibrate_margin(m,k):return np.sign(m)*(np.minimum(abs(m),30)+k*np.maximum(abs(m)-30,0))
def predict(f,fit,old_total):
 X=pd.DataFrame([f])[fit['cols']]; pace=float(fit['pace'].predict(X)[0]); eff=float(fit['eff'].predict(X)[0]); direct=float(fit['direct'].predict(X)[0]); structural=pace*eff/100+fit['ot_offset']; blend=fit['blend']; t=blend[0]*old_total+blend[1]*direct+blend[2]*structural
 return float(t),pace,float(structural)
