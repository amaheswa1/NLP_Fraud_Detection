"""EMSCAD text-only fraud classification. No test-set tuning."""
from __future__ import annotations
import argparse, json, re, html, hashlib, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity
from joblib import dump

TEXT_FIELDS = ['title','company_profile','description','requirements','benefits']
EXCLUDED = ['telecommuting','has_company_logo','has_questions','employment_type','required_experience','required_education','industry','function','location','department','salary_range','job_id']
SEEDS = [17,42,73]
SCAM_TERMS = re.compile(r'(?i)\b(?:wire transfer|western union|pay(?:ment)? fee|registration fee|send money|bank account|gift card|whatsapp|telegram|personal information)\b')

class UnionFind:
 def __init__(self,n): self.parent=list(range(n)); self.size=[1]*n
 def root(self,i):
  while self.parent[i]!=i:
   self.parent[i]=self.parent[self.parent[i]]; i=self.parent[i]
  return i
 def union(self,a,b):
  a,b=self.root(a),self.root(b)
  if a!=b:
   if self.size[a]<self.size[b]:a,b=b,a
   self.parent[b]=a;self.size[a]+=self.size[b]

def normalize(s):
 s=html.unescape(str(s or ''))
 s=re.sub(r'<[^>]*>',' ',s)
 return re.sub(r'\s+',' ',s).strip()

def prepare(path):
 df=pd.read_csv(path).fillna('')
 if 'fraudulent' not in df: raise ValueError('Expected EMSCAD CSV with fraudulent column')
 for c in TEXT_FIELDS:
  if c not in df:df[c]=''
 df['text']=df.apply(lambda r:' '.join(f'{c.upper()}: {normalize(r[c])}' for c in TEXT_FIELDS if normalize(r[c])),axis=1)
 df=df[df['text'].str.len()>15].copy().reset_index(drop=True)
 df['fraudulent']=pd.to_numeric(df['fraudulent'],errors='raise').astype(int)
 assert set(df.fraudulent.unique())<= {0,1}
 # Only explicitly listed linguistic text features enter the classifiers.
 return df

def grouped(df, threshold=.90, n_perm=64):
 """MinHash-LSH Jaccard 5-word shingles, with exact pair verification.
 Company grouping is additionally applied when a nonempty company name exists.
 Note: related ads with dissimilar text can still evade this approximate detector.
 """
 try:from datasketch import MinHash,MinHashLSH
 except ImportError as e:raise RuntimeError('Install requirements.txt (datasketch)') from e
 n=len(df); uf=UnionFind(n); lsh=MinHashLSH(threshold=threshold,num_perm=n_perm)
 signatures=[]; shingles=[]; near_edges=0
 for i,s in enumerate(df.text):
  words=re.findall(r'\w+',s.lower()); grams=set(' '.join(words[k:k+5]) for k in range(max(1,len(words)-4)))
  if not grams:grams={s.lower()}
  m=MinHash(num_perm=n_perm)
  for g in grams:m.update(g.encode())
  # Validate candidates using exact Jaccard (MinHash is for retrieving only)
  for key in lsh.query(m):
   j=int(key)
   a=grams; b=shingles[j]; sim=len(a&b)/max(1,len(a|b))
   if sim>=threshold:uf.union(i,j);near_edges+=1
  lsh.insert(str(i),m);shingles.append(grams);signatures.append(m)
 # Combine groups sharing a known employer name, even if postings are different.
 # COMPANY is not an input to classification; it is strictly a split criterion.
 companies={}
 for i,s in enumerate(df.get('company_profile',pd.Series(['']*n))):
  # Exact substantial profiles proxy for employer identity; may group boilerplate too.
  profile=normalize(s).lower()
  if len(profile)>120:
   key=hashlib.sha256(profile.encode()).hexdigest()
   if key in companies:uf.union(i,companies[key])
   else:companies[key]=i
 if 'company_name' in df:
  for i,s in enumerate(df.company_name):
   name=re.sub(r'\W+',' ',str(s).lower()).strip()
   if len(name)>=3:
    if name in companies:uf.union(i,companies[name])
    else:companies[name]=i
 group=np.array([uf.root(i) for i in range(n)])
 return group, {'near_duplicate_edges':near_edges,'clusters':len(set(group)), 'company_grouping_available':bool('company_name' in df),'company_profile_exact_groups':len(companies), 'warning':'Employer identity is unavailable in standard EMSCAD; identical nontrivial company profiles act as proxy, not proof of employer separation.'}

def split_three(y,groups,seed):
 """Group-disjoint ~70/15/15 partitions, best of many candidate group splits."""
 y=np.asarray(y); groups=np.asarray(groups); all_ids=np.arange(len(y)); rate=y.mean()
 def choose(ids, testfrac, local_seed):
  splitter=GroupShuffleSplit(n_splits=240,test_size=testfrac,random_state=local_seed)
  candidates=[]
  for left,right in splitter.split(ids,y[ids],groups[ids]):
   left_ids=ids[left];right_ids=ids[right]
   if len(np.unique(y[left_ids]))<2 or len(np.unique(y[right_ids]))<2:continue
   size_err=abs(len(right_ids)/len(ids)-testfrac)
   class_err=abs(y[right_ids].mean()-y[ids].mean())
   candidates.append((size_err+2*class_err,left_ids,right_ids))
  if not candidates:raise ValueError('Cannot obtain both classes in group-disjoint partitions. Examine group sizes.')
  return min(candidates,key=lambda t:t[0])[1:]
 trainval, test=choose(all_ids,.15,seed)
 train, val=choose(trainval,.15/.85,seed+101)
 assert not (set(groups[train])&set(groups[val]) or set(groups[train])&set(groups[test]) or set(groups[val])&set(groups[test]))
 return train,val,test

def metrics(y,p,threshold):
 pred=(p>=threshold).astype(int)
 return {'fraud_f1':float(f1_score(y,pred,zero_division=0)),'precision':float(precision_score(y,pred,zero_division=0)), 'recall':float(recall_score(y,pred,zero_division=0)), 'pr_auc':float(average_precision_score(y,p)) if len(np.unique(y))==2 else None, 'tn_fp_fn_tp':confusion_matrix(y,pred,labels=[0,1]).ravel().tolist(),'n':len(y),'fraud_n':int(sum(y))}

def choose_threshold(y,p):
 grid=np.unique(np.r_[np.linspace(.02,.98,197),p]); grid=grid[(grid>=.01)&(grid<=.99)]
 return float(sorted(grid,key=lambda t:(-f1_score(y,p>=t,zero_division=0),-recall_score(y,p>=t,zero_division=0),t))[0])

def stratified_bootstrap(y,p,thresh,seed,n=1000):
 rng=np.random.default_rng(seed); y=np.asarray(y);p=np.asarray(p)
 groups=[np.where(y==k)[0] for k in [0,1]]
 vals=[]
 for _ in range(n):
  ix=np.concatenate([rng.choice(ix,len(ix),replace=True) for ix in groups])
  vals.append(metrics(y[ix],p[ix],thresh)['fraud_f1'])
 return list(map(float,np.percentile(vals,[2.5,97.5])))

def paired_f1_difference_interval(y,p_a,threshold_a,p_b,threshold_b,seed=42,n=1000):
 """Paired stratified bootstrap for difference F1(A)-F1(B) on same test rows."""
 rng=np.random.default_rng(seed);y=np.asarray(y);p_a=np.asarray(p_a);p_b=np.asarray(p_b)
 strata=[np.where(y==k)[0] for k in (0,1)]; diffs=[]
 for _ in range(n):
  ids=np.concatenate([rng.choice(ix,size=len(ix),replace=True) for ix in strata])
  diffs.append(f1_score(y[ids],p_a[ids]>=threshold_a,zero_division=0)-f1_score(y[ids],p_b[ids]>=threshold_b,zero_division=0))
 return list(map(float,np.percentile(diffs,[2.5,97.5])))

def make_models(seed):
 return {
  'word_tfidf_lr':Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_df=.98,sublinear_tf=True,max_features=130000)),('clf',LogisticRegression(max_iter=1500,class_weight='balanced',C=2.0,random_state=seed))]),
  'char_tfidf_svm':Pipeline([('tfidf',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=180000,sublinear_tf=True)),('clf',CalibratedClassifierCV(LinearSVC(C=1.0,class_weight='balanced',random_state=seed),cv=3))])}

def diagnostic_examples(df,ids,y,p,threshold,limit=20):
 data=df.iloc[ids].copy();data['probability']=p;data['predicted']=(p>=threshold).astype(int)
 data['error_type']=np.where((data.fraudulent==1)&(data.predicted==0),'FN',np.where((data.fraudulent==0)&(data.predicted==1),'FP','correct'))
 data['scam_term']=data.text.map(lambda s:bool(SCAM_TERMS.search(s)))
 data['has_profile_text']=data.company_profile.fillna('').astype(str).str.len().gt(5)
 data['text_length']=data.text.str.len();data['html_present']=data.description.astype(str).str.contains(r'<\w+',regex=True)
 out=data[data.error_type!='correct'].copy().sort_values('probability')
 return out[['fraudulent','probability','predicted','error_type','scam_term','has_profile_text','text_length','html_present','text']].head(limit)

def adversarial_transform(text):
 """Label-preserving typography variant; NOT a credible simulation of contemporary fraud."""
 text=re.sub(r'(?i)\bapply now\b','submit your application',text)
 text=re.sub(r'(?i)\bremote position\b','work-from-home role',text)
 return re.sub(r'\s+',' ',text.replace(' • ',' | '))

def run_classical(csv,out,seed=42,bootstraps=1000):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 df=prepare(csv); groups,audit=grouped(df); y=df.fraudulent.to_numpy(); train,val,test=split_three(y,groups,seed)
 pd.DataFrame({'row':np.arange(len(df)),'split':['train' if i in set(train) else 'val' if i in set(val) else 'test' for i in range(len(df))],'group':groups,'label':y}).to_csv(out/'split_manifest.csv',index=False)
 (out/'data_audit.json').write_text(json.dumps({'original_count':len(pd.read_csv(csv)),'retained_count':len(df),'fraud_count':int(sum(y)),'excluded_nonlinguistic_columns':EXCLUDED,'allowed_text_columns':TEXT_FIELDS,'group_audit':audit,'split_counts':{x:{'n':len(ix),'fraud':int(y[ix].sum())} for x,ix in [('train',train),('validation',val),('test',test)]}},indent=2))
 rows=[];predictions={}
 for name,model in make_models(seed).items():
  t0=time.perf_counter(); model.fit(df.text.iloc[train],y[train]); runtime=time.perf_counter()-t0
  pval=model.predict_proba(df.text.iloc[val])[:,1];threshold=choose_threshold(y[val],pval)
  pt=model.predict_proba(df.text.iloc[test])[:,1];score=metrics(y[test],pt,threshold)
  score.update({'model':name,'seed':seed,'validation_threshold':threshold,'train_seconds':runtime,'f1_ci_95':stratified_bootstrap(y[test],pt,threshold,seed,bootstraps),'test_pr_auc':score['pr_auc']})
  rows.append(score);predictions[name]=(pt,threshold);dump(model,out/f'{name}.joblib')
  pd.DataFrame({'row':test,'fraudulent':y[test],'p_fraud':pt}).to_csv(out/f'{name}_test_predictions.csv',index=False)
  diagnostic_examples(df,test,y[test],pt,threshold).to_csv(out/f'{name}_errors.csv',index=False)
  pd.DataFrame({'label':y[test],'prob':pt,'transformed_text':df.text.iloc[test].map(adversarial_transform).values}).to_csv(out/f'{name}_paired_probe.csv',index=False)
  transformed=model.predict_proba(df.text.iloc[test].map(adversarial_transform))[:,1]
  (out/f'{name}_robustness.json').write_text(json.dumps({'original_f1':score['fraud_f1'],'typographic_probe_f1':metrics(y[test],transformed,threshold)['fraud_f1'],'important':'Paired synthetic formatting perturbation only; not a modern external test.'},indent=2))
 a=predictions['char_tfidf_svm'];b=predictions['word_tfidf_lr']
 (out/'paired_classical_f1_diff_ci.json').write_text(json.dumps({'difference':'char_tfidf_svm - word_tfidf_lr','ci_95':paired_f1_difference_interval(y[test],a[0],a[1],b[0],b[1],seed,bootstraps)},indent=2))
 (out/'classical_metrics.json').write_text(json.dumps(rows,indent=2))
 return rows

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--csv',default='data/fake_job_postings.csv');p.add_argument('--out',default='results/seed42');p.add_argument('--seed',type=int,default=42);p.add_argument('--bootstraps',type=int,default=1000)
 a=p.parse_args(); print(json.dumps(run_classical(a.csv,a.out,a.seed,a.bootstraps),indent=2))
