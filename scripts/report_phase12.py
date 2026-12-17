"""Generate validation figures and the seed-by-seed supplement from audited Phase 12 aggregates."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parents[1]/'results/phase12'
NAMES={'convnext_tiny':'ConvNeXt-Tiny','efficientnet_b3':'EfficientNet-B3'}
def figures(df,c):
    navy='#172f46'
    plt.rcParams.update({'font.family':'DejaVu Sans','text.color':navy,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy})
    fig,axes=plt.subplots(1,3,figsize=(14,5.35))
    fig.subplots_adjust(left=.245,right=.975,top=.72,bottom=.21,wspace=.20)
    fig.text(.025,.91,'Does final-grid regional attention improve classification?',weight='bold',fontsize=19)
    fig.text(.025,.84,'Change in percentage points against each comparator. Positive values favor the final-grid independent model.',fontsize=12)
    labels=['Plain classifier','Shared attention, 7 × 7','Independent, 14 × 14']*2
    ypos=[6,5,4,2,1,0]
    cols=['#007b74']*3+['#8251a2']*3
    sub=c[c.backbone.isin(NAMES)&c.contrast.isin(['independent_7 minus plain','independent_7 minus wide_7','independent_7 minus independent_14'])]
    assert len(sub)==6
    for j,(ax,k,title) in enumerate(zip(axes,['auc','f1','accuracy'],['Regional AUROC','22-class macro F1','22-class accuracy'])):
        for (_,r),y,col in zip(sub.iterrows(),ypos,cols):
            lo,hi=r[k+'_lo'],r[k+'_hi']
            ax.plot([lo,hi],[y,y],color=col,lw=2.7,solid_capstyle='round')
            ax.scatter([r[k]],[y],s=50,color=col,zorder=3)
            ax.text(1.015,y,f'{r[k]:+.2f}',ha='right',va='center',color=col,fontweight='bold',transform=ax.get_yaxis_transform())
        ax.axvline(0,linestyle='--',color='#8497aa',lw=1.25)
        ax.axhline(3,color='#d5dfe5',lw=1)
        ax.set_yticks(ypos,labels if j==0 else ['']*6,fontsize=10)
        ax.set_ylim(-.6,6.7)
        ax.tick_params(length=0,pad=7)
        ax.set_title(title,fontsize=13,fontweight='bold',pad=10)
        ax.set_xlim((-2.25,3.8) if j==0 else (-3.2,7.25) if j==1 else (-2.65,4.45))
        ax.set_xticks([-2,-1,0,1,2] if j==0 else [-2,0,2,4] if j==1 else [-2,-1,0,1,2,3])
        ax.grid(axis='x',alpha=.19)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():sp.set_visible(False)
    for lab,y,col in [('ConvNeXt-Tiny',6.84,cols[0]),('EfficientNet-B3',2.75,cols[-1])]:
        axes[0].text(-.035,y,lab,transform=axes[0].get_yaxis_transform(),ha='right',fontsize=12,color=col,fontweight='bold')
    fig.text(.025,.061,'Validation only   •   1,826 images   •   Three seeds   •   Paired 95% intervals from 3,000 image-family resamples   •   Exploratory comparisons',fontsize=10)
    fig.savefig(OUT/'comparison.png',dpi=155,bbox_inches='tight',pad_inches=.22)
    plt.close(fig)

    text=['# Phase 12 individual runs','',
          'All values refer to validation. Each row uses the checkpoint selected by mean regional AUROC. Best / end gives the selected and final training epochs. Differences in the notes use percentage points and same-seed references.','']
    for ab in ['12a','12b','12c','12d']:
        group=df[df.id.str.startswith(ab)]
        net=group.iloc[0].backbone
        independent=group.iloc[0].method=='independent_7'
        method='Independent regional attention' if independent else 'Wide shared attention'
        text+=[f'## {ab.upper()} · {NAMES[net]} · {method}','','| Seed | Best / end | Regional AUROC | Joint macro F1 | Joint accuracy | Brier | Minutes |','|---:|---:|---:|---:|---:|---:|---:|']
        for r in group.itertuples():
            text.append(f'| {r.seed} | {r.best} / {r.epochs} | {r.auc:.2%} | {r.f1:.2%} | {r.accuracy:.2%} | {r.brier:.4f} | {r.minutes:.1f} |')
        text+=['']
        for r in group.itertuples():
            def diff(arm,k):
                old=df[(df.seed==r.seed)&(df.backbone==net)&(df.method==arm)].iloc[0]
                return 100*(getattr(r,k)-old[k])
            before=r.method.replace('_7','_14')
            line=f'- **Seed {r.seed}.** Moving from 14 × 14 to 7 × 7 changed regional AUROC by {diff(before,"auc"):+.2f}, macro F1 by {diff(before,"f1"):+.2f} and accuracy by {diff(before,"accuracy"):+.2f}. '
            if independent:
                line+=f'The AUROC changes relative to final-grid wide sharing and plain classification were {diff("wide_7","auc"):+.2f} and {diff("flat22","auc"):+.2f}. '
            line+=f'The model got anatomy right and status wrong on {r.status_only} images. At a fixed 0.5 binary threshold it had {r.fn} false negatives and {r.fp} false positives.'
            text.append(line)
        text+=['']
    text+=['[Main report](README.md) · [Per-epoch records](epochs.csv) · [All checkpoints compared](runs.csv)']
    (OUT/'individual_runs.md').write_text('\n'.join(text)+'\n',encoding='utf8')


if __name__=='__main__':
    figures(pd.read_csv(OUT/'runs.csv'),pd.read_csv(OUT/'contrasts.csv'))
