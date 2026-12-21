"""Size/performance scatter from measured historical retrieval and stored parameter payloads."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]/'hf_release'
N=149459
F32=4
UNARY=N*900*F32
X2_12=N*768*F32
X2_24=N*1024*F32
# Checkpoint storage and arithmetic refer to the payload used by each tested inference path.
DATA=[
 ('Word2Energy v1',.12115079,165000988,'Word2Energy','W2E_IB2_SELECTOR_RUN.md','released SafeTensors file bytes'),
 ('Word2Vec 300 local',.18156746,158796*300*F32,'Vector baseline','W2E_E1_RANK_RESULT.md','158796 training-vocabulary float32 vectors'),
 ('v2 Wide',.18272487,UNARY,'Word2Energy','W2E_E1_DIRECT_RESULT.md','149459 x 900 float32 fields'),
 ('E1-R',.19124339,UNARY,'Word2Energy','W2E_E1_RANK_RESULT.md','149459 x 900 float32 fields'),
 ('v2 Wikilex',.200787,UNARY,'Word2Energy','W2E_WIKILEX_RESULT.md','149459 x 900 float32 fields'),
 ('RoBERTa24 X2Static',.234557,X2_24,'Pretrained teacher','W2E_X2STATIC_LARGE_RESULT.md','149459 x 1024 compact float32 vectors'),
 ('Word2Vec Google News',.23564,3644258522,'Vector baseline','W2E_HANDOFF_SGNS100_TO_SELECTOR_Z1.md','full original binary file bytes'),
 ('BERT24 X2Static',.259160,X2_24,'Pretrained teacher','W2E_X2STATIC_LARGE_RESULT.md','149459 x 1024 compact float32 vectors'),
 ('RoBERTa12 X2Static',.269927,X2_12,'Pretrained teacher','W2E_X2STATIC_TEACHER_RESULT.md','149459 x 768 compact float32 vectors'),
 ('Word2Energy v3',.2855291005291006,UNARY,'Word2Energy','W2E_QWEN_DISTILL_RESULT.md','149459 x 900 float32 fields'),
 ('Qwen 7B RRF',.42390873,5570829760+X2_12,'Pretrained teacher','W2E_LEXSUB_TEACHER_RESULT.md','pinned two AWQ SafeTensors shards 5570829760 bytes + RoBERTa static tail'),
]
colors={'Word2Energy':'#dd650d','Vector baseline':'#48525b','Pretrained teacher':'#6c7480'}
markers={'Word2Energy':'x','Vector baseline':'o','Pretrained teacher':'D'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.linewidth':.8})
fig,ax=plt.subplots(figsize=(9.5,6.5),dpi=200)
by_model={label:(score,size/2**20,kind) for label,score,size,kind,_,_ in DATA}
trajectory=['Word2Energy v1','v2 Wide','E1-R','v2 Wikilex','Word2Energy v3']
ax.plot([by_model[n][1] for n in trajectory],[by_model[n][0] for n in trajectory],color=colors['Word2Energy'],ls='--',lw=1.4,zorder=2)
# Each label offset is in typographic points so clustered checkpoints stay distinguishable.
offsets={
 'Word2Energy v1':(11,-3),'Word2Vec 300 local':(4,9),'v2 Wide':(24,-13),'E1-R':(26,0),'v2 Wikilex':(25,12),
 'RoBERTa24 X2Static':(19,7),'Word2Vec Google News':(-8,38),'BERT24 X2Static':(20,3),
 'RoBERTa12 X2Static':(-10,-15),'Word2Energy v3':(15,19),'Qwen 7B RRF':(-10,11),
}
for label,score,size,kind,_,_ in DATA:
    x=size/2**20;dx,dy=offsets[label];our=kind=='Word2Energy'
    ax.scatter(x,score,marker=markers[kind],s=52 if our else 38,color=colors[kind],linewidths=1.4 if our else .65,zorder=4)
    ax.annotate(f'{label}  {score:.3f}',(x,score),xytext=(dx,dy),textcoords='offset points',ha='right' if dx<0 else 'left',va='center',color=colors[kind],fontsize=8.6,fontweight='bold' if label=='Word2Energy v3' else 'normal',arrowprops={'arrowstyle':'-','color':colors[kind],'lw':.5,'alpha':.7} if label in ('v2 Wide','E1-R','v2 Wikilex','RoBERTa12 X2Static','Word2Energy v3','Word2Vec Google News') else None)
ax.set_xscale('log');ax.set_xlim(112,8900);ax.set_ylim(.09,.51)
ax.set_xticks([128,256,512,1024,2048,4096,8192],['128','256','512','1,024','2,048','4,096','8,192'])
from matplotlib.ticker import NullLocator, NullFormatter
ax.xaxis.set_minor_locator(NullLocator());ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_yticks([.1,.15,.2,.25,.3,.35,.4,.45,.5]);ax.set_xlabel('Inference weight payload (MiB, logarithmic scale)');ax.set_ylabel('Performance (MRR@10)')
ax.grid(True,which='major',color='#c9c9c9',lw=.65);ax.set_axisbelow(True)
ax.axhline(.5,ls=':',color='#999999',lw=1);ax.text(130,.496,'Target 0.50',fontsize=8,color='#777777',va='top')
ax.legend(handles=[Line2D([0],[0],marker=markers[k],color=c,linestyle='--' if k=='Word2Energy' else 'none',label=k,markersize=6) for k,c in colors.items()],loc='upper left',frameon=True,framealpha=.95,fontsize=9,bbox_to_anchor=(.012,.9))
fig.text(.08,.96,'Word2Energy: model size vs. synonym retrieval',fontsize=15,fontweight='bold');fig.text(.08,.925,'60 historical development anchors; point estimates',fontsize=10,color='#555555')
fig.text(.08,.025,'Payload includes stored weights/vectors, not runtime memory or measured energy. Training sources and coverage differ.',fontsize=8,color='#555555')
fig.subplots_adjust(left=.12,right=.94,top=.87,bottom=.14);fig.savefig(ROOT/'benchmark.png',bbox_inches='tight',pad_inches=.18);plt.close(fig)
with (ROOT/'benchmark.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(['model','historical_mrr10','payload_bytes','model_kind','result_note','payload_basis']);w.writerows(DATA)



