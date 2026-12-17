"""Render the Phase 13 validation figure and per-seed tables from aggregate files."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parents[1]/'results/phase13'
jobs=['12b','13a','13b','13c','13d','13e']
labels=['Independent attention','Uniform pooling','Residual attention','Ordinary ranking','Uniform reference','Dual reference']
d=pd.read_csv(out/'contrasts.csv')
runs=pd.read_csv(out/'runs.csv')
means=pd.read_csv(out/'means.csv').set_index('job')
reg=pd.read_csv(out/'regions.csv')
sw=pd.read_csv(out/'correction_switches.csv').groupby('job').mean()
ink='#152E44'
teal='#00796E'
copper='#BD4A25'
gray='#506576'
colors=[ink,teal,gray,gray,gray,copper]


def render():
    fig,axs=plt.subplots(1,3,figsize=(13,5.3))
    fig.subplots_adjust(left=.214,right=.97,bottom=.23,top=.73,wspace=.22)
    fig.text(.027,.908,'How do the five new models compare with independent attention?',fontsize=17,weight='bold',color=ink)
    fig.text(.027,.834,'MultiBoneX V2    /    ConvNeXt-Tiny    /    Validation    /    Phase 13 minus Phase 12B, in percentage points',fontsize=11,color=gray)
    comp=d[d.reference=='12b'].set_index('job').loc[jobs[1:]]
    for i,(k,title) in enumerate([('auc','Regional AUROC'),('f1','22-class macro F1'),('accuracy','22-class accuracy')]):
        ax=axs[i]
        ax.set_title(title,loc='left',weight='bold',color=ink,fontsize=12,pad=12)
        ax.axvline(0,color='#718492',linewidth=1,ls='--')
        ax.set_ylim(-.5,4.5)
        low=np.floor(comp[k+'_lo'].min()-.13)
        high=np.ceil(comp[k+'_hi'].max()+.13)
        ax.set_xlim(low,high)
        ax.set_xticks(np.arange(low,high+.001,1 if high-low<=5 else 2))
        ax.set_yticks([])
        for j,(_,row) in enumerate(comp.iterrows()):
            y=4-j
            c=colors[j+1]
            ax.axhline(y,color='#E9EEF2',lw=.8,zorder=-1)
            if i==0:
                ax.text(-.04,y,jobs[j+1].upper()+'   '+labels[j+1],transform=ax.get_yaxis_transform(),
                        ha='right',va='center',fontsize=10.5,color=c,weight='bold' if j in (0,4) else 'normal')
            ax.plot([row[k+'_lo'],row[k+'_hi']],[y,y],color=c,lw=2,solid_capstyle='round')
            ax.scatter(row[k],y,s=65,color=c,edgecolor='white',lw=1.2,zorder=5)
            ax.text(row[k],y+.19,f'{row[k]:+.2f}',ha='center',va='bottom',color=c,fontsize=9.5,weight='bold')
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color('#D1DCE3')
        ax.tick_params(colors=gray,length=0,pad=6)
    fig.text(.027,.094,'Dots show the mean difference across seeds 17, 41 and 73. Lines show paired 95% family bootstrap intervals. Positive differences favor Phase 13.',fontsize=10,color=ink)
    fig.text(.027,.044,'The 1,826 validation images belong to 1,547 similarity families. Intervals condition on the selected checkpoints and exclude training variability.',fontsize=9.5,color=gray)
    fig.savefig(out/'comparison.png',dpi=165,facecolor='white')
    plt.close(fig)


def tables():
    lines=['# Phase 13 validation details','','[Study decision](README.md) · [Seed metrics](runs.csv) · [Pairwise intervals](contrasts.csv) · [Regional results](regions.csv) · [Epoch histories](epochs.csv)','',
           'Each row uses the checkpoint selected by mean within-region status AUROC. Sensitivity and specificity use the marginal status probability at 0.5. Macro F1 and accuracy use the winning joint class. Brier is on the probability scale and lower is better.','']
    for job,label in zip(jobs,labels):
        lines.extend([f'## {job.upper()} · {label}','','| Seed | Best / total epochs | Regional AUROC | Pooled AUROC | Macro F1 | Accuracy | Brier | Sensitivity | Specificity | Minutes |',
                      '|---|---|---|---|---|---|---|---|---|---|'])
        for r in runs[runs.job==job].sort_values('seed').itertuples():
            lines.append(f'| {r.seed} | {r.best:.0f} / {r.epochs:.0f} | {r.auc:.2%} | {r.pooled_auc:.2%} | {r.f1:.2%} | {r.accuracy:.2%} | {r.brier:.4f} | {r.sensitivity:.2%} | {r.specificity:.2%} | {r.minutes:.1f} |')
        if job!='12b':
            r=d[(d.job==job)&(d.reference=='12b')].iloc[0]
            lines.extend(['',f'Matched regional AUROC differences from 12B were {r.auc_17:+.3f}, {r.auc_41:+.3f} and {r.auc_73:+.3f} percentage points in seed order.'])
        lines.append('')
    lines+=['## Regional status AUROC','','Each column averages the three seed scores. The support counts refer to images. The last column is in percentage points.','',
            '| Region | Images | Positive | 12B | 13A | 13B | 13C | 13D | 13E | 13E minus 12B |','|---|---|---|---|---|---|---|---|---|---|']
    for region,sub in reg.groupby('region'):
        t=sub.set_index('job').auc
        lines.append(f'| {region} | {sub.n.iloc[0]} | {sub.positive.iloc[0]} | '+' | '.join(f'{t[j]:.2%}' for j in jobs)+f' | {100*(t["13e"]-t["12b"]):+.2f} |')
    lines+=['','## Does the correction change predictions at inference?','',
            'The same model and input are evaluated with and without the correction. All changes below are on minus off. A fixed error is a previously incorrect joint prediction that becomes correct. A new error is the reverse. Counts are means per fit over 1,826 images. The model was trained with the correction in both cases.','',
            '| Model | Regional AUROC change, points | Macro F1 change, points | Accuracy change, points | Mean absolute change in status probability | Joint class changes | Fixed errors | New errors |',
            '|---|---|---|---|---|---|---|---|']
    for r in d[d.reference=='off'].itertuples():
        s=sw.loc[r.job]
        lines.append(f'| {r.job.upper()} | {r.auc:+.3f} | {r.f1:+.3f} | {r.accuracy:+.3f} | {s.mean_abs_status_change:.4f} | {s.joint_switches:.1f} | {s.fixed:.1f} | {s.spoiled:.1f} |')
    (out/'details.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    render()
    tables()
