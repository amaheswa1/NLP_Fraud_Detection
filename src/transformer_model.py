"""DistilBERT with head+tail tokens; fixed split shared with classical models."""
from pathlib import Path
import json,time,random,argparse
import numpy as np
import pandas as pd
from .pipeline import prepare,choose_threshold,metrics,stratified_bootstrap,diagnostic_examples,adversarial_transform,paired_f1_difference_interval

def run(csv,manifest,out,seed=42,epochs=3,batch_size=8,max_length=512):
 import torch
 from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, DataCollatorWithPadding
 from sklearn.utils.class_weight import compute_class_weight
 from datasets import Dataset
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 df=prepare(csv); split=pd.read_csv(manifest)
 if not np.array_equal(split.label.to_numpy(),df.fraudulent.to_numpy()):raise ValueError('Manifest and data labels mismatch')
 model_name='distilbert/distilbert-base-uncased'
 tokenizer=AutoTokenizer.from_pretrained(model_name)
 lengths=[]
 def encode(text):
  ids=tokenizer.encode(text,add_special_tokens=False,truncation=False)
  lengths.append(len(ids))
  room=max_length-2
  if len(ids)>room:
   left=room//2;right=room-left
   ids=ids[:left]+ids[-right:]
  return {'input_ids':tokenizer.build_inputs_with_special_tokens(ids),'attention_mask':[1]*(len(ids)+2)}
 enc=[encode(s) for s in df.text]
 (out/'truncation_audit.json').write_text(json.dumps({'total':len(df),'exceeds_model_limit_count':int(sum(np.array(lengths)>max_length-2)),'exceeds_model_limit_rate':float(np.mean(np.array(lengths)>max_length-2)),'median_tokens':float(np.median(lengths)),'p95_tokens':float(np.percentile(lengths,95)),'head_tail_policy':'first 255 and last 255 tokens, plus CLS and SEP'},indent=2))
 def dataset(part):
  ids=np.where(split.split==part)[0]
  return Dataset.from_dict({'input_ids':[enc[i]['input_ids'] for i in ids],'attention_mask':[enc[i]['attention_mask'] for i in ids],'labels':df.fraudulent.to_numpy()[ids].tolist()}),ids
 train,tr=dataset('train');val,vi=dataset('val');test,ti=dataset('test')
 model=AutoModelForSequenceClassification.from_pretrained(model_name,num_labels=2)
 weights=compute_class_weight('balanced',classes=np.array([0,1]),y=df.fraudulent.to_numpy()[tr]);weights=torch.tensor(weights,dtype=torch.float32)
 class WeightedTrainer(Trainer):
  def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
   labels=inputs.pop('labels'); outputs=model(**inputs)
   loss=torch.nn.functional.cross_entropy(outputs.logits,labels,weight=weights.to(outputs.logits.device))
   return (loss,outputs) if return_outputs else loss
 params=dict(output_dir=str(out/'checkpoints'),num_train_epochs=epochs,per_device_train_batch_size=batch_size,per_device_eval_batch_size=batch_size*2,learning_rate=2e-5,weight_decay=.01,logging_steps=100,save_strategy='no',report_to='none',seed=seed,fp16=bool(torch.cuda.is_available()),dataloader_num_workers=0)
 args=TrainingArguments(**params)
 trainer=WeightedTrainer(model=model,args=args,train_dataset=train,eval_dataset=val,data_collator=DataCollatorWithPadding(tokenizer))
 start=time.perf_counter();trainer.train();duration=time.perf_counter()-start
 def probs(ds):
  logits=trainer.predict(ds).predictions
  return torch.softmax(torch.tensor(logits),dim=-1)[:,1].numpy()
 pv=probs(val);threshold=choose_threshold(df.fraudulent.to_numpy()[vi],pv)
 pt=probs(test);labels=df.fraudulent.to_numpy()[ti];score=metrics(labels,pt,threshold)
 score.update({'model':'distilbert_head_tail','seed':seed,'validation_threshold':threshold,'train_seconds':duration,'f1_ci_95':stratified_bootstrap(labels,pt,threshold,seed),'test_pr_auc':score['pr_auc']})
 pd.DataFrame({'row':ti,'fraudulent':labels,'p_fraud':pt}).to_csv(out/'transformer_test_predictions.csv',index=False)
 baseline_path=Path(manifest).parent/'char_tfidf_svm_test_predictions.csv'
 baseline_score=Path(manifest).parent/'classical_metrics.json'
 if baseline_path.exists() and baseline_score.exists():
  baseline_df=pd.read_csv(baseline_path)
  if np.array_equal(baseline_df.row.to_numpy(),ti):
   best=next(r for r in json.loads(baseline_score.read_text()) if r['model']=='char_tfidf_svm')
   paired=paired_f1_difference_interval(labels,pt,threshold,baseline_df.p_fraud.to_numpy(),best['validation_threshold'],seed=seed)
   (out/'paired_transformer_vs_char_svm_ci.json').write_text(json.dumps({'difference':'distilbert_head_tail - char_tfidf_svm','paired_f1_diff_ci_95':paired},indent=2))
 (out/'transformer_metrics.json').write_text(json.dumps(score,indent=2)); diagnostic_examples(df,ti,labels,pt,threshold).to_csv(out/'distilbert_errors.csv',index=False)
 trainer.save_model(str(out/'model'));tokenizer.save_pretrained(str(out/'model'))
 (out/'threshold.json').write_text(json.dumps({'validation_threshold':threshold}))
 # Robustness check: changed layout only, label remains the same.
 mutated=[encode(adversarial_transform(t)) for t in df.text.iloc[ti]]
 probe=Dataset.from_dict({'input_ids':[x['input_ids'] for x in mutated],'attention_mask':[x['attention_mask'] for x in mutated],'labels':labels.tolist()})
 pp=probs(probe)
 (out/'robustness.json').write_text(json.dumps({'original_f1':score['fraud_f1'],'typographic_probe_f1':metrics(labels,pp,threshold)['fraud_f1'],'important':'synthetic typography perturbation, not temporal generalization evidence'},indent=2))
 return score
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--csv',default='data/fake_job_postings.csv');p.add_argument('--manifest',default='results/seed42/split_manifest.csv');p.add_argument('--out',default='results/seed42/transformer');p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch-size',type=int,default=8);a=p.parse_args()
 print(json.dumps(run(a.csv,a.manifest,a.out,a.seed,a.epochs,a.batch_size),indent=2))
