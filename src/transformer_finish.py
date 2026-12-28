"""Final EMSCAD GPU experiment: DistilBERT and fair paired 512-token input-policy audit.
No test-label use in model selection or threshold tuning. All results require actual execution.
"""
from __future__ import annotations
import os,json,random,time,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset,DataLoader

MAX_LENGTH=512
BASE='distilbert/distilbert-base-uncased'

def prepare_data(csv,manifest):
 from src.pipeline import prepare
 df=prepare(csv); split=pd.read_csv(manifest)
 if len(df)!=len(split) or not np.array_equal(df.fraudulent.to_numpy(),split.label.to_numpy()):
  raise ValueError('Split manifest no longer matches preprocessed CSV')
 if not set(split.split.unique()).issubset({'train','val','test'}): raise ValueError('Bad split labels')
 for part in ['train','val','test']:
  if not (split.split==part).any():raise ValueError('Missing split '+part)
 if not (split.groupby('group')['split'].nunique()<=1).all():raise ValueError('Group leakage!')
 return df,split

def tokenize_data(texts,tokenizer):
 return [tokenizer.encode(x,add_special_tokens=False,truncation=False) for x in texts]

def choose_tokens(ids,mode):
 room=MAX_LENGTH-tokenizer_special_tokens()
 if len(ids)<=room:return ids
 if mode=='head_tail':return ids[:room//2]+ids[-(room-room//2):]
 if mode=='head':return ids[:room]
 raise ValueError(mode)

def tokenizer_special_tokens():return 2

class ClassificationData(Dataset):
 def __init__(self,indices,all_tokens,all_labels,tokenizer,mode):
  self.indices=np.asarray(indices);self.tokens=all_tokens;self.labels=all_labels;self.tokenizer=tokenizer;self.mode=mode
 def __len__(self):return len(self.indices)
 def __getitem__(self,pos):
  i=int(self.indices[pos]); tok=choose_tokens(self.tokens[i],self.mode)
  input_ids=self.tokenizer.build_inputs_with_special_tokens(tok)
  return {'input_ids':input_ids,'attention_mask':[1]*len(input_ids),'labels':int(self.labels[i])}

def make_loader(data,tokenizer,batch_size=8,shuffle=False):
 import torch
 from torch.nn.utils.rnn import pad_sequence
 def collate(batch):
  ids=pad_sequence([torch.tensor(x['input_ids'],dtype=torch.long) for x in batch],batch_first=True,padding_value=tokenizer.pad_token_id)
  mask=(ids!=tokenizer.pad_token_id).long()
  lab=torch.tensor([x['labels'] for x in batch],dtype=torch.long)
  return {'input_ids':ids,'attention_mask':mask,'labels':lab}
 return DataLoader(data,batch_size=batch_size,shuffle=shuffle,collate_fn=collate,num_workers=0,pin_memory=torch.cuda.is_available())

def probs(model,loader,device):
 import torch
 model.eval();outputs=[]
 with torch.inference_mode():
  for batch in loader:
   ids=batch['input_ids'].to(device); mask=batch['attention_mask'].to(device)
   logits=model(input_ids=ids,attention_mask=mask).logits
   outputs.append(logits.float().softmax(-1)[:,1].cpu().numpy())
 return np.concatenate(outputs)

def score(y,p,thr):
 pred=(p>=thr).astype(int)
 return dict(fraud_f1=float(f1_score(y,pred,zero_division=0)),precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),pr_auc=float(average_precision_score(y,p)),threshold=float(thr),tn_fp_fn_tp=confusion_matrix(y,pred,labels=[0,1]).ravel().tolist(),n=int(len(y)),fraud_n=int(sum(y)))

def bootstrap(y,p,t,seed=42,n=1000):
 rng=np.random.default_rng(seed);neg=np.where(y==0)[0];pos=np.where(y==1)[0];out=[]
 for _ in range(n):
  ix=np.r_[rng.choice(neg,len(neg),replace=True),rng.choice(pos,len(pos),replace=True)]
  out.append(f1_score(y[ix],p[ix]>=t,zero_division=0))
 return np.percentile(out,[2.5,97.5]).tolist()

def run(csv,manifest,out,epochs=3,batch_size=8,seed=42,train_policy='head_tail'):
 import torch
 from transformers import AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup
 from src.pipeline import choose_threshold
 if not torch.cuda.is_available():raise RuntimeError('T4 GPU required for this experiment; enable GPU in Colab first')
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 df,split=prepare_data(csv,manifest); y=df.fraudulent.to_numpy()
 tokenizer=AutoTokenizer.from_pretrained(BASE)
 all_tokens=tokenize_data(df.text,tokenizer)
 lengths=np.array([len(x)+tokenizer.num_special_tokens_to_add(pair=False) for x in all_tokens])
 if tokenizer.num_special_tokens_to_add(pair=False)!=2:raise ValueError('Expected two DistilBERT special tokens')
 parts={p:np.flatnonzero(split.split.to_numpy()==p) for p in ('train','val','test')}
 audit={'tokenizer':BASE,'max_sequence_length':MAX_LENGTH,'total_postings':len(y),'exceeds_512_count':int((lengths>512).sum()),'exceeds_512_rate':float((lengths>512).mean()),'p50_tokens':float(np.median(lengths)),'p95_tokens':float(np.percentile(lengths,95)),'p99_tokens':float(np.percentile(lengths,99)),'by_split':{},'by_label':{},'head_tail_policy':'first 255 and last 255 content tokens plus two special tokens','head_policy':'first 510 content tokens plus two special tokens'}
 for name,ids in parts.items():audit['by_split'][name]={'count':len(ids),'exceeds_512_count':int((lengths[ids]>512).sum()),'exceeds_512_rate':float((lengths[ids]>512).mean())}
 for label in (0,1):
  ids=np.flatnonzero(y==label);audit['by_label'][str(label)]={'count':len(ids),'exceeds_512_count':int((lengths[ids]>512).sum()),'exceeds_512_rate':float((lengths[ids]>512).mean())}
 (out/'truncation_audit.json').write_text(json.dumps(audit,indent=2))
 pd.DataFrame({'row':np.arange(len(y)),'split':split.split,'fraudulent':y,'token_count_including_special_tokens':lengths,'exceeds_512':lengths>512}).to_csv(out/'token_lengths.csv',index=False)
 print('Exact token truncation audit:',json.dumps({'exceeds_512_count':audit['exceeds_512_count'],'exceeds_512_rate':audit['exceeds_512_rate']},indent=2),flush=True)
 tr=make_loader(ClassificationData(parts['train'],all_tokens,y,tokenizer,train_policy),tokenizer,batch_size,shuffle=True)
 model=AutoModelForSequenceClassification.from_pretrained(BASE,num_labels=2).cuda()
 weights=compute_class_weight('balanced',classes=np.array([0,1]),y=y[parts['train']]);weights=torch.tensor(weights,dtype=torch.float32,device='cuda')
 optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
 total_steps=len(tr)*epochs;scheduler=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=int(total_steps*.06),num_training_steps=total_steps)
 scaler=torch.amp.GradScaler('cuda');history=[];t0=time.time()
 for ep in range(epochs):
  model.train();losses=[]
  for step,batch in enumerate(tr):
   optimizer.zero_grad(set_to_none=True)
   with torch.autocast(device_type='cuda',dtype=torch.float16):
    logits=model(input_ids=batch['input_ids'].cuda(non_blocking=True),attention_mask=batch['attention_mask'].cuda(non_blocking=True)).logits
    loss=torch.nn.functional.cross_entropy(logits.float(),batch['labels'].cuda(non_blocking=True),weight=weights)
   scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
   scaler.step(optimizer);scaler.update();scheduler.step();losses.append(float(loss.item()))
   if (step+1)%250==0:print(f'Epoch {ep+1}/{epochs}: batch {step+1}/{len(tr)} loss {np.mean(losses[-50:]):.4f}',flush=True)
  rec={'epoch':ep+1,'mean_train_loss':float(np.mean(losses)),'seconds_elapsed':round(time.time()-t0,1)};history.append(rec);print(rec,flush=True)
 (out/'train_history.json').write_text(json.dumps(history,indent=2))
 model.save_pretrained(out/'fine_tuned_head_tail');tokenizer.save_pretrained(out/'fine_tuned_head_tail')
 prediction_rows=[];results={}
 for policy in ('head_tail','head'):
  val_loader=make_loader(ClassificationData(parts['val'],all_tokens,y,tokenizer,policy),tokenizer,batch_size*2)
  test_loader=make_loader(ClassificationData(parts['test'],all_tokens,y,tokenizer,policy),tokenizer,batch_size*2)
  pval=probs(model,val_loader,'cuda');threshold=choose_threshold(y[parts['val']],pval)
  ptest=probs(model,test_loader,'cuda');s=score(y[parts['test']],ptest,threshold)
  s.update({'f1_ci_95':bootstrap(y[parts['test']],ptest,threshold,seed=seed),'model':f'distilbert_{policy}_inference','seed':seed,'epochs':epochs,'train_policy':train_policy,'train_seconds':round(time.time()-t0,1),'note':'Both inference policies use the SAME model trained on head+tail sequences; this is a paired input-policy sensitivity test, not independent models.'})
  results[policy]=s
  prediction_rows.append(pd.DataFrame({'row':parts['test'],'label':y[parts['test']],'policy':policy,'p_fraud':ptest,'prediction':(ptest>=threshold).astype(int)}))
 pd.concat(prediction_rows).to_csv(out/'transformer_test_predictions_both_policies.csv',index=False)
 # Paired F1 difference CI for the two policies, using exactly matching test indices.
 a=prediction_rows[0].p_fraud.to_numpy();b=prediction_rows[1].p_fraud.to_numpy();t1=results['head_tail']['threshold'];t2=results['head']['threshold'];ya=y[parts['test']]
 rng=np.random.default_rng(seed);ix0=np.where(ya==0)[0];ix1=np.where(ya==1)[0];dif=[]
 for _ in range(1000):
  ix=np.r_[rng.choice(ix0,len(ix0),replace=True),rng.choice(ix1,len(ix1),replace=True)]
  dif.append(f1_score(ya[ix],a[ix]>=t1)-f1_score(ya[ix],b[ix]>=t2))
 results['paired_head_tail_minus_head_f1_ci_95']=np.percentile(dif,[2.5,97.5]).tolist()
 results['truncation_audit_summary']={k:audit[k] for k in ('total_postings','exceeds_512_count','exceeds_512_rate','p50_tokens','p95_tokens')}
 (out/'FINAL_transformer_results.json').write_text(json.dumps(results,indent=2))
 print('COMPLETE RESULTS:',json.dumps(results,indent=2),flush=True)
 return results

if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--csv',default='data/fake_job_postings.csv')
 parser.add_argument('--manifest',default='results/seed42/split_manifest.csv')
 parser.add_argument('--out',default='results/seed42/transformer_completed')
 parser.add_argument('--epochs',type=int,default=3)
 parser.add_argument('--batch-size',type=int,default=8)
 args=parser.parse_args();run(args.csv,args.manifest,args.out,args.epochs,args.batch_size)
