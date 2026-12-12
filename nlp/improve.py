"""Reproduce v2 experiment. Synthetic examples are exploratory, not external evidence."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, fbeta_score
from nlp.data import load_data, split_data
from nlp.models.logistic import build_logistic_regression
ROOT = Path(__file__).resolve().parent
ART = ROOT / 'artifacts'
REGRESSION = 'URGENT! Your bank account has been suspended. Verify your account details immediately to restore access.'

def read_examples(name):
    return pd.DataFrame(json.loads((ROOT / 'dataset' / name).read_text(encoding='utf-8')), columns=['label','message'])

def scores(model, df):
    return model.predict_proba(df.message)[:, list(model.classes_).index('spam')]

def binary(y,p,t=.5):
    pred=np.where(p>=t,'spam','ham'); tn,fp,fn,tp=confusion_matrix(y,pred,labels=['ham','spam']).ravel()
    return dict(TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,pos_label='spam',zero_division=0),recall=recall_score(y,pred,pos_label='spam'),f1=f1_score(y,pred,pos_label='spam',zero_division=0))

def policy(y,p,low,high):
    y=np.asarray(y); pred=np.where(p>=high,'spam',np.where(p<=low,'ham','suspicious')); n=len(y); decided=pred!='suspicious'
    return dict(rows=n,ham_as_spam=int(sum((y=='ham')&(pred=='spam'))),spam_as_ham=int(sum((y=='spam')&(pred=='ham'))),ham_review=int(sum((y=='ham')&~decided)),spam_review=int(sum((y=='spam')&~decided)),coverage=float(decided.mean()),decided_accuracy=float((pred[decided]==y[decided]).mean()) if decided.any() else None)

def main():
    sub,val,train,test=split_data(load_data()); aug=read_examples('synthetic_training.json'); challenge=read_examples('challenge_examples.json')
    assert not set(aug.message)&set(challenge.message)
    assert not (set(aug.message)|set(challenge.message)) & set(pd.concat([train,test]).message)
    # Fit candidate using only original sub-training data and hand-authored examples.
    b=build_logistic_regression().fit(sub.message,sub.label)
    a=pd.concat([sub,aug],ignore_index=True); c=build_logistic_regression().fit(a.message,a.label)
    bv=binary(val.label,scores(b,val)); cv=binary(val.label,scores(c,val))
    # Quality gate on original validation only; no test/challenge-based selection.
    use_aug=cv['f1'] >= bv['f1']-.02 and cv['FP']<=bv['FP']+4
    selected=c if use_aug else b; p=scores(selected,val)
    # Choose the largest lower threshold with at most 2 spam releases on validation.
    low=max([t for t in [.05,.10,.15,.20,.25,.30,.35] if policy(val.label,p,t,.75)['spam_as_ham']<=2],default=.05)
    # Conservative upper threshold: maximize coverage with <=1% ham marked spam.
    high=min([t for t in [.65,.70,.75,.80,.85,.90] if policy(val.label,p,low,t)['ham_as_spam']<=.01*sum(val.label=='ham')],default=.90)
    validation_policy=policy(val.label,p,low,high)
    baseline=joblib.load(ART/'spam_model.joblib')
    final_train=pd.concat([train,aug],ignore_index=True) if use_aug else train
    final=build_logistic_regression().fit(final_train.message,final_train.label)
    joblib.dump(final,ART/'spam_model_v2.joblib',compress=3)
    report={'synthetic_training_rows':len(aug),'synthetic_challenge_rows':len(challenge),'selected_augmented':bool(use_aug),'validation_baseline':bv,'validation_candidate':cv,'thresholds':{'ham_max':low,'spam_min':high},'validation_policy':validation_policy,'results':{}}
    for name,df in [('historical_test',test),('synthetic_challenge',challenge),('known_regression',pd.DataFrame([('spam',REGRESSION)],columns=['label','message']))]:
        bp=scores(baseline,df); fp=scores(final,df)
        entry={'baseline_policy':policy(df.label,bp,.499999999,.5),'v2_policy':policy(df.label,fp,low,high)}
        if name!='known_regression': entry.update(baseline_binary=binary(df.label,bp),v2_binary=binary(df.label,fp))
        else: entry.update(baseline_spam_score=float(bp[0]),v2_spam_score=float(fp[0]))
        report['results'][name]=entry
    (ART/'v2_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
