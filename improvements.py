"""Cheap span reranking; all answers remain exact buyer substrings."""
import re, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
VERTICALS=('Goods','Transport','Realty','Services')
PRICE=re.compile(r'(?<!\w)\d+(?:[ \u00a0.,]\d+)*(?:\s*(?:тыс(?:яч[а-я]*)?\.?|млн\.?|миллион[а-я]*|руб(?:л[а-я]*)?\.?|[кkтtрp₽$€]))?',re.I)
WORDS=['за','до','максимум','бюджет','готов','забер','куп','отда','устро','цен','сто','торг','руб','тыс','млн','достав','доплат','скид','обмен','час','мин','дней','дня','год','человек','размер','айфон','iphone','купил','покупал','нашел','нашёл','продал','продан','уехал','хотел','могу','нал','дорог','дешев','итого','всего','каждый','метр','кг','адрес','телефон','спасибо']
def clean(s):
 s=re.sub(r'^(за|до|максимум)\s+','',s.strip(),flags=re.I)
 return re.sub(r'[?.,!]+$','',s).strip()
def candidates(record,vertical):
 sample,sl,el=record; text=sample['text'];offs=np.array(sample['offsets']);turn=np.array(sample['token_turn_ids']);n=len(turn)
 score=sl[:,None]+el[None,:];ii,jj=np.indices(score.shape)
 legal=(ii>0)&(jj>=ii)&(jj<ii+15)&(turn[:,None]>0)&(turn[:,None]==turn[None,:])
 score=np.where(legal,score,-1e9)
 top=np.argsort(score.ravel())[-24:][::-1];pairs=[divmod(int(k),n) for k in top if score.ravel()[k]>-1e8]
 spans={}
 def add(a,b,i,j):
  raw=text[a:b];s=clean(raw)
  if not s:return
  a+=raw.find(s);b=a+len(s)
  key=(a,b)
  if key not in spans:spans[key]=(i,j,float(sl[i]+el[j]))
 for i,j in pairs:add(int(offs[i,0]),int(offs[j,1]),i,j)
 # Numeric candidates expose precise boundaries even inside a wordpiece.
 for match in PRICE.finditer(text):
  a,b=match.span();idx=np.where((offs[:,0]<=a)&(offs[:,1]>a)&(turn>0))[0];end=np.where((offs[:,0]<b)&(offs[:,1]>=b)&(turn>0))[0]
  if not len(idx) or not len(end):continue
  i,j=int(idx[0]),int(end[0])
  if j<i or j-i>=15 or turn[i]!=turn[j]:continue
  add(a,b,i,j)
  # Include bare number: labels do not always include suffixes.
  number=re.match(r'\d+(?:[ \u00a0.,]\d+)*',match.group())
  if number:
   be=a+number.end();ei=np.where((offs[:,0]<be)&(offs[:,1]>=be)&(turn>0))[0]
   if len(ei):add(a,be,i,int(ei[0]))
 if not spans:return [],np.empty((0,1)),[]
 best=max(v[2] for v in spans.values());cls=float(sl[0]+el[0]);maxturn=max(turn.max(),1)
 preds=[];features=[];contexts=[]
 for (a,b),(i,j,s) in spans.items():
  answer=text[a:b];left=text[max(0,a-90):a].lower();right=text[b:b+90].lower();ctx=left+' ANSWER '+right
  msg_start=text.rfind('Покупатель: ',0,a)+12;msg_end=text.find('\nПродавец:',b)
  msg=text[max(0,msg_start): msg_end if msg_end>=0 else len(text)].lower()
  num=re.sub(r'[^\d.,]','',answer)
  feats=[s-cls,s-best,float(sl[i]-sl[0]),float(el[j]-el[0]),j-i+1,len(answer),a/max(len(text),1),turn[i]/maxturn,len(spans),len(re.findall(r'\d+',answer)),int(bool(re.search(r'\d',answer))),int(bool(re.search(r'[кkтtрp₽$€]|тыс|млн|руб',answer,re.I))),int(' ' in answer),int(',' in answer),int('.' in answer),int(bool(re.fullmatch(r'\d{1,2}[.:]\s*\d{2}',answer))),int(bool(re.search(r'<[^>]*$',left))),int(b<len(text) and text[b].isalnum()),int(a>0 and text[a-1].isalnum()),len(re.findall(r'\d',answer)),len(msg),float(sl[i]),float(el[j])]
  feats += [int(vertical==v) for v in VERTICALS]
  feats += [int(w in left[-60:]) for w in WORDS]+[int(w in right[:60]) for w in WORDS]
  preds.append(answer);features.append(feats);contexts.append(ctx)
 return preds,np.asarray(features,dtype=np.float32),contexts

def metric(df,pred):
 scores={}
 for v in VERTICALS:
  mask=df.vertical.to_numpy()==v;y=df.target.to_numpy()[mask];p=np.asarray(pred)[mask]
  denom=sum(y!='NONE')+sum(p!='NONE');scores[v]=2*sum((y==p)&(y!='NONE'))/denom if denom else 0.
 return float(np.mean(list(scores.values()))),scores

def tune(df,spans,scores):
 thresholds={}
 for v in VERTICALS:
  mask=df.vertical.to_numpy()==v;y=df.target.to_numpy()[mask];p=np.asarray(spans)[mask];s=np.asarray(scores)[mask]
  valid=(p!='NONE')&np.isfinite(s);order=np.argsort(-s[valid]);ss=s[valid][order];correct=((p[valid]==y[valid])&(y[valid]!='NONE'))[order]
  if not len(ss):thresholds[v]=1e10;continue
  ends=np.r_[np.where(ss[:-1]!=ss[1:])[0],len(ss)-1];f=2*np.cumsum(correct)[ends]/(ends+1+sum(y!='NONE'))
  k=int(np.argmax(f));thresholds[v]=float(ss[ends[k]]) if f[k]>0 else float(np.nextafter(ss[0],np.inf))
 return thresholds

def apply(df,spans,scores,t):
 return np.where((np.asarray(spans)!='NONE')&(np.asarray(scores)>=df.vertical.map(t).to_numpy()),spans,'NONE')

def flatten(records,df):
 texts=[];features=[];groups=[];labels=[];contexts=[]
 for idx,rec in enumerate(records):
  ps,x,ctx=candidates(rec,df.iloc[idx].vertical)
  if not ps:continue
  texts.extend(ps);features.extend(x);groups.extend([idx]*len(ps));contexts.extend(ctx)
  if 'target' in df:labels.extend([int(p==df.iloc[idx].target and p!='NONE') for p in ps])
 return np.array(texts),np.array(features,dtype=np.float32),np.array(groups),np.array(labels),contexts

def choose(texts,groups,prob,n):
 spans=np.full(n,'NONE',dtype=object);scores=np.full(n,-1e10)
 for k in range(len(texts)):
  idx=groups[k]
  if prob[k]>scores[idx]:spans[idx]=texts[k];scores[idx]=prob[k]
 return spans,scores

def new_ranker():
 return HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=10,learning_rate=.07,min_samples_leaf=35,random_state=42,early_stopping=False)
