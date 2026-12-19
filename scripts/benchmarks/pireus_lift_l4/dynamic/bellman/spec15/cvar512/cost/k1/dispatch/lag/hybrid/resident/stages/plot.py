"""Clean event residuals and a separate internal timing view."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statistics import mean

with open('summary.csv') as f:
    rows={r['arm']:r for r in csv.DictReader(f) if r['group']=='all'}
with open('clocks.csv') as f:
    clocks=list(csv.DictReader(f))
fig,(ax,detail)=plt.subplots(1,2,figsize=(11.7,4.3),layout='constrained')
labels=['GPU4','Pré-calculada','Fundida','CUDA Graph']
for i,(k,c) in enumerate(zip(['GPU4','Precomputed','Fused','Graph'],['#284f79','#889399','#158170','#746399'])):
    residual=float(rows[k]['residual'])
    ax.barh(i,residual,color=c,height=.59)
    ax.text(residual+.7,i,f'{residual:.2f}',va='center')
ax.set_yticks(range(4),labels)
ax.set_title('Custo residual por lote',loc='left',weight='bold')
ax.set_xlabel('µs acima da rota escolhida, sem marcadores internos')
ax.invert_yaxis()
for i,k in enumerate(('GPU4','Fused')):
    left=0
    for label,stage,c in [('Sonda','prefix','#284f79'),('Intervalo','handoff','#dd8d3c'),('Decisão','lookup','#158170')]:
        v=mean(float(r[k+'_'+stage]) for r in clocks)
        detail.barh(i,v,left=left,height=.44,color=c,label=label if i==0 else None)
        left+=v
    detail.text(left+.45,i,f'{left:.2f}',va='center')
detail.set_yticks([0,1],['GPU4','Fundida'])
detail.set_ylim(1.65,-.53)
detail.legend(ncol=3,loc='lower left',frameon=False,fontsize=9)
detail.set_title('Sonda e decisão isoladas',loc='left',weight='bold')
detail.set_xlabel('µs medidos com o relógio interno da GPU')
for a in (ax,detail):
    a.set_xlim(0,a.get_xlim()[1]*1.15)
    a.spines[['right','top','left']].set_visible(False)
    a.grid(axis='x',alpha=.16)
fig.suptitle('H16K1 na L4   •   1.872 lotes de 65.536 decisões   •   médias de duas medições separadas',fontsize=13)
fig.savefig('stages.png',dpi=145)
