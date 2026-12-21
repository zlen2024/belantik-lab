"""Historical-development panel chart from recorded Word2Energy experiments."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]/'hf_release'
DATA=[
 ('Word2Energy v1 selector',.12115079,'Energy checkpoint','W2E_IB2_SELECTOR_RUN.md'),
 ('Word2Vec 300 (local)',.18156746,'Vector baseline','W2E_E1_RANK_RESULT.md'),
 ('Word2Energy v2 Wide',.18272487,'Energy checkpoint','W2E_E1_DIRECT_RESULT.md'),
 ('Word2Energy E1-R',.19124339,'Energy checkpoint','W2E_E1_RANK_RESULT.md'),
 ('Word2Energy v2 Wikilex',.200787,'Energy checkpoint','W2E_WIKILEX_RESULT.md'),
 ('RoBERTa24 X2Static',.234557,'Pretrained teacher','W2E_X2STATIC_LARGE_RESULT.md'),
 ('Word2Vec Google News',.23564,'Vector baseline','W2E_HANDOFF_SGNS100_TO_SELECTOR_Z1.md'),
 ('BERT24 X2Static',.259160,'Pretrained teacher','W2E_X2STATIC_LARGE_RESULT.md'),
 ('RoBERTa12 X2Static',.269927,'Pretrained teacher','W2E_X2STATIC_TEACHER_RESULT.md'),
 ('Word2Energy v3 (Qwen distill)',.2855291005291006,'Energy checkpoint','W2E_QWEN_DISTILL_RESULT.md'),
 ('Qwen 7B RRF',.42390873,'Pretrained teacher','W2E_LEXSUB_TEACHER_RESULT.md'),
]
colors={'Energy checkpoint':'#146c60','Vector baseline':'#596777','Pretrained teacher':'#a66127'}
markers={'Energy checkpoint':'o','Vector baseline':'s','Pretrained teacher':'D'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.linewidth':.8,'mathtext.default':'regular'})
fig,ax=plt.subplots(figsize=(8.6,6.4),dpi=200)
for i,(label,value,kind,_) in enumerate(DATA):
    ax.scatter(value,i,s=67 if 'v3' in label else 47,c=colors[kind],marker=markers[kind],edgecolors='white',linewidths=.7,zorder=4)
    ax.text(value+.011,i,f'{value:.3f}',va='center',fontsize=9,color='#222222',fontweight='bold' if 'v3' in label else 'normal')
ax.set_yticks(range(len(DATA)),[d[0] for d in DATA]);ax.set_xlim(.08,.535);ax.set_ylim(-.6,len(DATA)-.35)
ax.set_xticks(np.arange(.1,.51,.1));ax.set_xlabel('Mean reciprocal rank at 10 (MRR@10)');ax.xaxis.grid(True,color='#d9d9d9',linewidth=.6);ax.yaxis.grid(True,color='#e8e8e8',linewidth=.5);ax.set_axisbelow(True)
ax.axvline(.5,c='#777777',linestyle='--',lw=.9);ax.text(.5,len(DATA)-.45,'Target 0.50',ha='right',va='bottom',fontsize=8,color='#555555')
for side in ('top','right','left'):ax.spines[side].set_visible(False)
ax.tick_params(axis='y',length=0,pad=7);ax.tick_params(axis='x',direction='out',length=3)
fig.text(.06,.96,'Historical synonym retrieval benchmark',fontsize=15,fontweight='bold');fig.text(.06,.923,'60 anchors, reused development panel',fontsize=10,color='#555555')
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([0],[0],marker=markers[k],color='none',markerfacecolor=c,markeredgecolor=c,label=k,markersize=6) for k,c in colors.items()],loc='lower center',bbox_to_anchor=(.54,.07),ncol=3,frameon=False,fontsize=9)
fig.text(.06,.026,'Point estimates; differing training sources and coverage (Google News: 52.7% candidate OOV).',fontsize=8,color='#555555')
fig.subplots_adjust(left=.33,right=.96,top=.87,bottom=.18);fig.savefig(ROOT/'benchmark.png',bbox_inches='tight',pad_inches=.2);plt.close(fig)
with (ROOT/'benchmark.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(['model','historical_mrr10','model_kind','result_note']);w.writerows(DATA)
