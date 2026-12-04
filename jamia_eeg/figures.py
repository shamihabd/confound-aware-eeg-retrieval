"""Recreate the five paper figure *contents* and four quantitative tables.

Figures follow the paper's experimental groupings and metrics. Graphic design
need not pixel-match the archived submitted images.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from .report import load_data,t_interval

def _ci_pct(group,field):
    a=group.groupby('subject')[field].mean().to_numpy(float)
    mean,lo,hi=t_interval(a)
    return round(mean*100,2),round(lo*100,2),round(hi*100,2)

def make_tables(folder,out):
    o=Path(out);o.mkdir(parents=True,exist_ok=True)
    d=load_data(folder);r,c,l,h=d['ridge'],d['matching'],d['loso'],d['human']
    sources=[]
    for model,label in [('EEGNet_BN_saved','EEGNet-BN'),('Ridge_bandpower','Spectral Ridge'),
           ('Ridge_raw_meanstd','Raw-stat Ridge'),('Ridge_perseg_meanstd','Segment-stat Ridge')]:
        part=r[r.model==model];sources.append(dict(method=label,
            top1=_ci_pct(part,'top1'),top5=_ci_pct(part,'top5'),
            mrr=tuple(round(x,4) for x in t_interval(part.groupby('subject').mrr.mean()))))
    chance=(r[r.model=='EEGNet_BN_saved'].copy())
    sources.append(dict(method='Random chance',top1=_ci_pct(chance.rename(columns={'chance_top1':'q1'}),'q1'),
                        top5=_ci_pct(chance.rename(columns={'chance_top5':'q5'}),'q5'),
                        mrr=tuple(round(x,4) for x in t_interval(chance.groupby('subject').chance_mrr.mean()))))
    pd.DataFrame(sources).to_csv(o/'Table1_Fair_Baselines.csv',index=False)
    condnames={'random':'Random','length_matched':'Length matched','duration_matched':'Duration matched','joint_matched':'Jointly matched'}
    rows=[]
    for key,label in condnames.items():
        part=c[c.condition==key]
        rows.append(dict(condition=label,top1=_ci_pct(part,'top1'),top3=_ci_pct(part,'top3'),
             mrr=round(part.groupby('subject').mrr.mean().mean(),4),
             word_gap=round(part.groupby('subject').mean_word_diff.mean().mean(),2),
             duration_gap=round(part.groupby('subject').mean_duration_diff.mean().mean(),1)))
    pd.DataFrame(rows).to_csv(o/'Table2_Confound_Matching.csv',index=False)
    lrows=[]
    for label,prefix in [('Within participant','within'),('LOSO','loso_same_bank'),('Chance','chance'),('Within minus LOSO','difference')]:
        if prefix=='chance':pnames=('chance_top1','chance_top5','chance_mrr')
        else:pnames=tuple(f'{prefix}_{s}' for s in ('top1','top5','mrr'))
        values=[]
        for j,col in enumerate(pnames):
            if prefix=='difference':
                # Task13 keys: difference_top1, difference_top5, difference_mrr
                col=['difference_top1','difference_top5','difference_mrr'][j]
            independent=l.groupby('subject')[col].mean().to_numpy(float)
            mean,lo,hi=t_interval(independent)
            factor=100 if j<2 else 1
            values.append(tuple(round(v*factor,2 if j<2 else 4) for v in (mean,lo,hi)))
        lrows.append(dict(evaluation=label,top1=values[0],top5=values[1],mrr=values[2]))
    pd.DataFrame(lrows).to_csv(o/'Table3_Matched_Bank_LOSO.csv',index=False)
    from .human import summarize_human
    vals=summarize_human(h)
    pd.DataFrame([dict(measure=k,value=str(v)) for k,v in vals.items()]).to_csv(o/'Table4_Human_Relevance.csv',index=False)

def make_figures(folder,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    o=Path(out);o.mkdir(parents=True,exist_ok=True)
    d=load_data(folder);r,c,l,h=d['ridge'],d['matching'],d['loso'],d['human']
    def save(fig,name):
        fig.savefig(o/name,dpi=220,bbox_inches='tight')
        plt.close(fig)
    # Figure 1: workflow (schematic only).
    fig,ax=plt.subplots(figsize=(11,5));ax.set_xlim(0,10);ax.set_ylim(0,5);ax.axis('off')
    boxes=[(3,4,'ZuCo2: 18 subjects, 12,503 trials'),(3,3.1,'105-channel EEG preprocessing'),
           (0.6,2.05,'Sentence-disjoint within-person EEGNet'),
           (5.5,2.05,'17-to-1 LOSO EEGNet'),
           (2.8,.9,'Matched candidate banks + fair baselines'),
           (3,.05,'Controls, statistics, human pilot')]
    for x,y,t in boxes:
        w=4.1 if x in (3,2.8) else 4.
        rect=FancyBboxPatch((x,y),w,.65,boxstyle='round,pad=0.07',facecolor='white',edgecolor='#4e6d87',linewidth=1.4)
        ax.add_patch(rect);ax.text(x+w/2,y+.32,t,ha='center',va='center',fontsize=9)
    for (x0,y0,x1,y1) in [(5.05,4,5.05,3.8),(5.05,3.1,2.6,2.8),(5.05,3.1,7.55,2.8),(2.6,2.05,4.8,1.65),(7.55,2.05,4.8,1.65),(4.8,.9,5.05,.7)]:
        ax.annotate('',xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle='->',color='#667c90'))
    save(fig,'Figure1_Study_Workflow.png')
    # Figure 2: within-participant baselines.
    models=[('EEGNet_BN_saved','EEGNet-BN'),('Ridge_bandpower','Spectral Ridge'),
            ('Ridge_raw_meanstd','Raw mean/std Ridge'),('Ridge_perseg_meanstd','Segment mean/std Ridge')]
    means=[];errlo=[];errhi=[]
    for model,label in models:
        mean,lo,hi=t_interval(r[r.model==model].groupby('subject').top5.mean())
        means.append(100*mean);errlo.append(100*(mean-lo));errhi.append(100*(hi-mean))
    fig,ax=plt.subplots(figsize=(8,4.5))
    yy=np.arange(4);ax.barh(yy,means,xerr=[errlo,errhi],capsize=4)
    ax.set_yticks(yy,[n for _,n in models]);ax.invert_yaxis();ax.set_xlabel('Top-5 accuracy (%)')
    ax.axvline(100*r[r.model=='EEGNet_BN_saved'].groupby('subject').chance_top5.mean().mean(),linestyle='--',color='black',label='Chance')
    ax.legend();ax.set_title('Sentence-disjoint retrieval across methods');save(fig,'Figure2_Fair_Baselines.png')
    # Figure 3: conditioned retrieval and matching quality.
    cond=['random','length_matched','duration_matched','joint_matched'];labels=['Random','Length','Duration','Both']
    vals=[];word=[];duration=[];low=[];high=[]
    for name in cond:
        dd=c[c.condition==name];m,lo,hi=t_interval(dd.groupby('subject').top1.mean())
        vals.append(m*100);low.append((m-lo)*100);high.append((hi-m)*100)
        word.append(dd.groupby('subject').mean_word_diff.mean().mean());duration.append(dd.groupby('subject').mean_duration_diff.mean().mean())
    fig,axs=plt.subplots(1,3,figsize=(12,3.5))
    axs[0].bar(labels,vals,yerr=[low,high],capsize=3);axs[0].axhline(10,color='black',ls='--')
    axs[0].set_title('Top-1 accuracy (%)');axs[1].bar(labels,word);axs[1].set_title('Word-count gap')
    axs[2].bar(labels,duration);axs[2].set_title('Duration gap (samples)')
    for a in axs:a.tick_params(axis='x',rotation=20)
    fig.tight_layout();save(fig,'Figure3_Confound_Matching.png')
    # Figure 4: matched-bank LOSO.
    participant=l.groupby('subject')[['within_top5','loso_same_bank_top5','difference_top5']].mean()
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for _,row in participant.iterrows():axs[0].plot([0,1],[row.within_top5*100,row.loso_same_bank_top5*100],color='gray',alpha=.5)
    axs[0].plot([0,1],[participant.within_top5.mean()*100,participant.loso_same_bank_top5.mean()*100],linewidth=3)
    axs[0].set_xticks([0,1],['Within','LOSO']);axs[0].set_ylabel('Top-5 accuracy (%)')
    order=participant.sort_values('difference_top5')
    axs[1].scatter(order.difference_top5*100,order.index)
    axs[1].set_xlabel('Within − LOSO (percentage points)')
    fig.tight_layout();save(fig,'Figure4_Matched_Bank_LOSO.png')
    # Figure 5: 135 original rating scores and model/relevance relationship.
    rating_colors = ['#708090', '#C58A55', '#7A9E8E', '#A87C79']
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for i,(name,selected) in enumerate([('Exact',h[h.exact_gold_match.astype(bool)]),('Nonidentical',h[~h.exact_gold_match.astype(bool)])]):
        ratings=selected[['rater_1','rater_2','rater_3']].to_numpy().ravel()
        counts=np.array([(ratings==v).mean() for v in (1,2,3,4)])
        bottom=0
        for rating,share in zip((1,2,3,4),counts):
            axs[0].bar(name,share*100,bottom=bottom*100,
                       color=rating_colors[rating-1],
                       label=str(rating) if i==0 else None)
            bottom+=share
    axs[0].set_ylabel('Rating distribution (%)')
    axs[0].legend(title='Rating', loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)
    ratings=h[['rater_1','rater_2','rater_3']].mean(axis=1)
    exact=h.exact_gold_match.astype(bool)
    axs[1].scatter(h.loc[~exact,'model_cosine'],ratings[~exact],color='#7A9E8E',label='Nonidentical')
    axs[1].scatter(h.loc[exact,'model_cosine'],ratings[exact],color='#C58A55',label='Exact match')
    axs[1].set_xlabel('Model cosine similarity');axs[1].set_ylabel('Mean human relevance (1–4)');axs[1].legend()
    fig.tight_layout();save(fig,'Figure5_Human_Relevance.png')
