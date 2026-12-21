"""Historical-development panel chart from recorded Word2Energy experiments."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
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
colors={'Energy checkpoint':'#1c8c7d','Vector baseline':'#73839d','Pretrained teacher':'#d18141'}
fig,ax=plt.subplots(figsize=(11,7.4),dpi=165);fig.patch.set_facecolor('#fdfcf9');ax.set_facecolor('#fdfcf9')
for i,(label,value,kind,_) in enumerate(DATA):
    ax.barh(i,value,height=.66,color='#087d70' if 'v3' in label else colors[kind],alpha=.97)
    ax.text(value+.009,i,f'{value:.3f}',va='center',fontsize=10,color='#263444',fontweight='bold' if 'v3' in label else 'normal')
ax.set_yticks(range(len(DATA)),[d[0] for d in DATA],fontsize=10);ax.set_xlim(0,.535);ax.set_xlabel('MRR@10  ·  higher is better',fontsize=11);ax.xaxis.grid(True,alpha=.16);ax.set_axisbelow(True)
ax.axvline(.5,color='#606d78',ls='--',lw=1.1);ax.text(.5,len(DATA)-.25,'Target 0.50',ha='right',va='bottom',fontsize=9,color='#606d78')
for side in ('top','right','left'):ax.spines[side].set_visible(False)
ax.spines['bottom'].set_color('#c1c5c8');ax.tick_params(axis='y',length=0,pad=8);ax.tick_params(axis='x',colors='#526372')
fig.text(.085,.955,'Word2Energy — historical synonym retrieval',fontsize=18,fontweight='bold',color='#182730');fig.text(.085,.91,'60 anchors · reused development panel · point estimates',fontsize=11,color='#586874')
fig.legend(handles=[Patch(facecolor=c,label=k) for k,c in colors.items()],loc='lower center',bbox_to_anchor=(.53,.062),ncol=3,frameon=False,fontsize=10)
fig.text(.085,.024,'Different training sources/coverage; Google News has 52.7% candidate OOV. Qwen is a teacher, not an energy checkpoint.',fontsize=8.7,color='#586874')
fig.subplots_adjust(left=.32,right=.95,top=.855,bottom=.18);fig.savefig(ROOT/'benchmark.png',facecolor=fig.get_facecolor(),bbox_inches='tight',pad_inches=.22);plt.close(fig)
with (ROOT/'benchmark.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(['model','historical_mrr10','model_kind','result_note']);w.writerows(DATA)
