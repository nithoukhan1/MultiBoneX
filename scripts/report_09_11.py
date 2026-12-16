"""Create per-run review and publication figures using aggregate results only."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

BASE=Path(__file__).resolve().parents[1]
NET={'efficientnet_b3':'EfficientNet-B3','densenet121':'DenseNet-121','resnet50':'ResNet-50',
     'convnext_tiny':'ConvNeXt-Tiny','swin_t':'Swin Transformer Tiny'}
ARM={'flat22':'Plain 22-class','se22':'Added SE','cbam22':'CBAM','wide':'Wide shared attention',
     'independent':'Independent regional attention','shared':'Averaged maps','binary':'Direct binary','uniform':'Uniform pooling'}
INK='#132f44'
TEAL='#087865'
BRICK='#ae461e'
MUTED='#536878'
def short(s):
    return s[3:].title() if s.startswith('Leg') else s

def review(out,df,reg,curves):
    d=df.set_index(['backbone','method','seed'])
    by_id=reg.pivot(index='id',columns='region',values='auc')
    ref={'flat22':'cbam22','cbam22':'flat22','se22':'flat22','wide':'flat22',
         'independent':'wide','binary':'flat22','uniform':'independent'}
    pages=[]
    for prefix,heading in [('09','Phase 09 · First baseline runs'),('10','Phase 10 · Repeated baselines'),
                            ('11a','Phase 11 · DenseNet-121'),('11b','Phase 11 · ResNet-50'),
                            ('11c','Phase 11 · ConvNeXt-Tiny'),('11d','Phase 11 · Swin Transformer Tiny')]:
        lines=['# '+heading,'','17 December 2026 · Validation only · 1,826 images, 11 regions.',
               '','AUROC is the equal-weighted mean of within-region areas under the ROC curve for status. All differences compare the same seed and backbone. Each row uses the best validation epoch. F1 and accuracy use the winning joint class.','',
               '| Run | Method | Seed | Best / stop | AUROC | Macro F1 | Accuracy | Brier ↓ | Minutes |',
               '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        items=df[df.id.str.startswith(prefix)]
        notes=[]
        for r in items.itertuples():
            b=d.loc[(r.backbone,ref[r.method],r.seed)]
            fmt=lambda n:'—' if pd.isna(n) else f'{100*n:.2f}%'
            lines.append(f'| {r.id} | {ARM[r.method]} | {r.seed} | {r.best} / {r.epochs} | {fmt(r.auc)} | {fmt(r.f1)} | {fmt(r.accuracy)} | {r.brier:.4f} | {r.minutes:.1f} |')
            change=by_id.loc[r.id]-by_id.loc[b.id]
            weakest=by_id.loc[r.id].idxmin()
            peak=change.idxmax()
            low=change.idxmin()
            paragraph=f'Against {b.id} ({ARM[ref[r.method]]}), regional AUROC changed by **{100*(r.auc-b.auc):+.2f} points**'
            if pd.notna(r.f1):
                paragraph+=f', joint macro F1 by {100*(r.f1-b.f1):+.2f} and accuracy by {100*(r.accuracy-b.accuracy):+.2f}.'
            else:
                paragraph+=f' and pooled binary AUROC by {100*(r.pooled_auc-b.pooled_auc):+.2f} points. This model has two outputs.'
            if r.method=='independent':
                flat=d.loc[(r.backbone,'flat22',r.seed)]
                paragraph+=f' Relative to plain classification ({flat.id}) the regional AUROC difference was {100*(r.auc-flat.auc):+.2f} points.'
            paragraph+=f' The largest regional difference was {short(peak)} ({100*change[peak]:+.2f}) and the smallest was {short(low)} ({100*change[low]:+.2f}).'
            paragraph+=f' The lowest absolute AUROC was {short(weakest)} at {fmt(by_id.loc[r.id,weakest])}.'
            paragraph+=f' At a fixed 0.5 cutoff there were {int(r.fn_half)} false negatives and {int(r.fp_half)} false positives.'
            paragraph+=f' The final epoch was {r.drop_pp:.2f} AUROC points below the selected epoch.'
            if r.epochs==35:paragraph+=' This run reached the 35-epoch cap.'
            if r.id=='11d05':
                paragraph+=' The exported notebook lacks execution of its last verification cell. Local independent checks covered the source, ZIP, both checkpoints, history, metrics and prediction replay.'
            notes+=['',f'### {r.id} · {ARM[r.method]} · seed {r.seed}','',paragraph]
        lines+=['','## Paired observations','',
                'Differences use unrounded scores. Regional extremes are descriptive. Foot has 27 validation images and ankle 37. The validation set also selected checkpoints.']
        lines+=notes+['','[All 84 run records](runs.csv) · [Regional scores](regional_runs.csv) · [Epoch histories](curves.csv) · [Paired estimates](contrasts.csv)']
        (out/(prefix+'.md')).write_text('\n'.join(lines)+'\n',encoding='utf8')
        pages.append(len(items))
    assert sum(pages)==72

def forest(out,contrasts):
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.5),dpi=155)
    fig.subplots_adjust(left=.195,right=.98,top=.72,bottom=.21,wspace=.13)
    fig.text(.02,.925,'Does regional attention improve status classification?',fontsize=19,color=INK,fontweight='bold')
    fig.text(.02,.852,'Difference in mean regional AUROC, percentage points   /   1,826 validation images   /   3 training seeds',fontsize=11,color=MUTED)
    for j,(ax,method,title) in enumerate(zip(axes,['wide','flat22'],['Compared with wide shared attention','Compared with plain 22-class classification'])):
        ax.set_title(title,color=INK,loc='left',fontsize=11.5,pad=11,fontweight='bold')
        ax.axvline(0,color='#8597a3',ls='--',lw=1.1)
        ax.axhline(4.5,color='#d6dfe3',lw=.9)
        for i,net in enumerate([*NET,'all_five']):
            s=contrasts[(contrasts.network==net)&(contrasts.method=='independent')&(contrasts.reference==method)].iloc[0]
            color=TEAL if s.auc_pp>=0 else BRICK
            ax.plot([s.auc_low,s.auc_high],[i,i],lw=2.5,color=color)
            ax.scatter([s.auc_pp],[i],s=43,marker='D' if i==5 else 'o',color=color,zorder=3)
            ax.text(3.9,i,f'{s.auc_pp:+.2f}',ha='right',va='center',fontsize=10.5,color=color,fontweight='bold')
        ax.set_xlim(-4.1,4.1);ax.set_ylim(5.5,-.5)
        ax.set_yticks(range(6),[*NET.values(),'Five-backbone mean'] if not j else ['']*6)
        ax.set_xticks(range(-4,4))
        ax.tick_params(length=0,pad=7,colors=INK,labelsize=10)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True);ax.grid(axis='x',color='#edf1f3')
    fig.text(.02,.067,'Positive values favor independent regional attention. Lines show paired 95% intervals from 3,000 image-family resamples.',fontsize=10,color=MUTED)
    fig.text(.02,.023,'Intervals condition on selected checkpoints and fixed backbones. They exclude model selection and retraining uncertainty.',fontsize=10,color=MUTED)
    fig.savefig(out/'attention_comparison.png',facecolor='white');plt.close(fig)

def matrix(out,means):
    fig,axs=plt.subplots(1,2,figsize=(13.3,5.3),dpi=150)
    fig.subplots_adjust(left=.175,right=.99,top=.705,bottom=.19,wspace=.11)
    fig.text(.02,.919,'Five backbones, five ways to classify the same radiographs',fontsize=19,color=INK,fontweight='bold')
    fig.text(.02,.845,'Average over three seeds   /   MultiBoneX V2 validation   /   Darker cells indicate higher scores within each panel',fontsize=11,color=MUTED)
    for j,(ax,key,title) in enumerate(zip(axs,['auc','f1'],['Mean regional AUROC (%)','22-class macro F1 (%)'])):
        m=100*means.pivot(index='backbone',columns='method',values=key).loc[list(NET),list(ARM)[:5]].values
        ax.set_title(title,color=INK,loc='left',fontsize=12,pad=12,fontweight='bold')
        img=ax.imshow(m,cmap='GnBu',aspect='auto',vmin=m.min()-.15,vmax=m.max()+.15)
        for y,x in np.ndindex(m.shape):
            ax.text(x,y,f'{m[y,x]:.2f}',ha='center',va='center',fontsize=11,
                    color='white' if img.norm(m[y,x])>.63 else INK,
                    fontweight='bold' if m[y,x]==m[y].max() else 'normal')
        ax.set_xticks(range(5),['Plain','Added SE','CBAM','Wide\nshared','Independent\nregional'])
        ax.set_yticks(range(5),list(NET.values()) if j==0 else ['']*5)
        ax.tick_params(length=0,pad=8,colors=INK,labelsize=10)
        ax.spines[:].set_visible(False)
    fig.text(.02,.035,'Bold numbers are row maxima. Small differences do not establish superiority. No official test scores are shown.',fontsize=10,color=MUTED)
    fig.savefig(out/'backbones.png',facecolor='white');plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--preview',action='store_true')
    out=BASE/('artifacts/review_09_11' if parser.parse_args().preview else 'results/cross_backbone')
    load=lambda k:pd.read_csv(out/(k+'.csv'))
    review(out,load('runs'),load('regional_runs'),load('curves'))
    matrix(out,load('means'))
    forest(out,load('contrasts'))
