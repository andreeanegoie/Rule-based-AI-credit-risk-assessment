from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from scipy.stats import binomtest

HERE=Path(__file__).resolve().parent
OUT=HERE/'advanced_validation_outputs';OUT.mkdir(exist_ok=True)
DATA=pd.read_csv(HERE/'training_data.csv')
assert len(DATA)==1120 and 'Risk' in DATA
# Reuse actual rule definitions, exactly as supplied in the original notebook.
nb=json.load(open(HERE/'model_2_rule_ablation_8_vs_14.ipynb'))
source=''.join(nb['cells'][7]['source'])
exec(source.split('# Verify that multiple rules')[0],globals())
REDUCED={'C1','C3','C5','C6','C7','C8','C11','C14'}

def simple(row):
    if row['Credit amount']>7500:return 'bad'
    elif row['Duration']>36:return 'bad'
    elif row['Checking account']=='little':return 'bad'
    elif row['Saving accounts']=='rich':return 'good'
    elif row['Credit amount']<=1500:return 'good'
    return 'good'

def weighted(row,rules):
    a=normalise_applicant(row)
    score=sum(weight for _,_,weight,cond in rules if cond(a))
    return 'bad' if score>=RISK_THRESHOLD else 'good'

MODELS={'5 sequential':simple,'8 weighted':lambda r:weighted(r,[x for x in RULES_COMPLEX if x[0] in REDUCED]),'14 weighted':lambda r:weighted(r,RULES_COMPLEX)}
def predict(frame,func):
    return np.array([func(r) for r in frame.to_dict('records')])
def calc(y,pred):
    return {'Accuracy (%)':100*accuracy_score(y,pred),'Precision bad (%)':100*precision_score(y,pred,pos_label='bad',zero_division=0),'Recall bad (%)':100*recall_score(y,pred,pos_label='bad',zero_division=0),'F1 bad (%)':100*f1_score(y,pred,pos_label='bad',zero_division=0), 'False negatives':int(((y=='bad')&(pred=='good')).sum()),'False positives':int(((y=='good')&(pred=='bad')).sum())}

# IMPORTANT: Rules are fixed, there is no fitting on folds. Five folds are five stratified scoring subsets, not trained CV.
skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
rows=[]
for fold,(_,v_idx) in enumerate(skf.split(DATA,DATA.Risk),1):
    sub=DATA.iloc[v_idx];y=sub.Risk.to_numpy()
    for name,fn in MODELS.items():
        rows.append({'Fold':fold,'Model':name,'n':len(sub),**calc(y,predict(sub,fn))})
fold_df=pd.DataFrame(rows);fold_df.to_csv(OUT/'five_fold_scores.csv',index=False)
summary=(fold_df.groupby('Model')[['Accuracy (%)','Precision bad (%)','Recall bad (%)','F1 bad (%)']].agg(['mean','std']).round(2))
summary.columns=[f'{a} {b}' for a,b in summary.columns]
summary.to_csv(OUT/'five_fold_summary.csv')

# 280 holdout as used previously, preserves old 75:25 split.
_,holdout=train_test_split(DATA,test_size=.25,random_state=42,stratify=DATA['Risk'])
y=holdout.Risk.to_numpy()
full=predict(holdout,MODELS['14 weighted'])
full_metrics=calc(y,full)
ab_rows=[]
for ruleid,description,weight,_ in RULES_COMPLEX:
    smaller=[r for r in RULES_COMPLEX if r[0]!=ruleid]
    reduced=predict(holdout,lambda a:weighted(a,smaller))
    met=calc(y,reduced)
    flips=int((full!=reduced).sum())
    ab_rows.append({'Removed':ruleid,'Condition':description,'Weight':weight,
                    'Changed classifications':flips,
                    'Delta accuracy pp':met['Accuracy (%)']-full_metrics['Accuracy (%)'],
                    'Delta recall pp':met['Recall bad (%)']-full_metrics['Recall bad (%)'],
                    'Delta F1 pp':met['F1 bad (%)']-full_metrics['F1 bad (%)'],
                    'Delta false negatives':met['False negatives']-full_metrics['False negatives'],
                    'Delta false positives':met['False positives']-full_metrics['False positives'],
                    **met})
ab=pd.DataFrame(ab_rows);ab.to_csv(OUT/'individual_rule_ablation_280.csv',index=False)

# Direction of perturbation: baseline -> altered. Fixed validation set.
changes=[('Amount +5%',lambda a:a.update({'Credit amount':a['Credit amount']*1.05})),('Amount -5%',lambda a:a.update({'Credit amount':max(0,a['Credit amount']*.95)})),('Duration +1 month',lambda a:a.update({'Duration':int(a['Duration'])+1})),('Duration -1 month',lambda a:a.update({'Duration':max(1,int(a['Duration'])-1)}))]
sens=[]
for name,fn in MODELS.items():
    originals=predict(holdout,fn)
    for label,alter in changes:
        altered=[]
        for row in holdout.to_dict('records'):
            alter(row);altered.append(fn(row))
        altered=np.asarray(altered)
        sens.append({'Model':name,'Change':label,'Good to bad':int(((originals=='good')&(altered=='bad')).sum()),'Bad to good':int(((originals=='bad')&(altered=='good')).sum()),'Total changed':int((originals!=altered).sum()),'Pct changed':100*(originals!=altered).mean()})
sensitivity=pd.DataFrame(sens);sensitivity.to_csv(OUT/'directional_sensitivity_280.csv',index=False)

# visualize 5-fold metrics without implying fitting
fig,axes=plt.subplots(1,2,figsize=(11,4.3))
models=list(MODELS)
for ax,metric in zip(axes,['Accuracy (%)','Recall bad (%)']):
    for i,name in enumerate(models):
        sub=fold_df[fold_df.Model==name]
        ax.scatter([i]*len(sub),sub[metric],marker='o',alpha=.5,s=40)
        ax.errorbar(i,sub[metric].mean(),yerr=sub[metric].std(ddof=1),fmt='s',capsize=4,color='black')
    ax.set_xticks(range(3),models);ax.set_ylim(0,100);ax.set_ylabel(metric)
    ax.grid(axis='y',alpha=.25)
fig.suptitle('Fixed-rule results on five stratified subsets (n=224 each)')
fig.tight_layout();fig.savefig(OUT/'five_fold_performance.png',dpi=200,bbox_inches='tight');plt.close(fig)

fig,ax=plt.subplots(figsize=(10,5))
ax.bar(ab['Removed'],ab['Delta recall pp'])
ax.axhline(0,color='black',linewidth=.8)
ax.set_xlabel('Rule removed from 14-rule model');ax.set_ylabel('Change in bad-risk recall (percentage points)')
ax.set_title('Individual rule removal: change in recall on original validation set')
ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.tight_layout();fig.savefig(OUT/'individual_rule_ablation.png',dpi=200,bbox_inches='tight');plt.close(fig)

print('FOLD SUMMARY\n',summary.to_string())
print('\nABLATION\n',ab[['Removed','Changed classifications','Delta accuracy pp','Delta recall pp','Delta false negatives','Delta false positives']].round(2).to_string(index=False))
print('\nSENSITIVITY\n',sensitivity.to_string(index=False))
print('\nFILES',OUT)
