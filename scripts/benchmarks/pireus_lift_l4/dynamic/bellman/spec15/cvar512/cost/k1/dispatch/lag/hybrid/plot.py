"""Comparison of transition costs by controller and plateau length."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

with open('summary.csv') as f:
    data={(r['mode'],int(r['dwell']),r['kind'],r['arm']):r for r in csv.DictReader(f)}
fig,axs=plt.subplots(2,2,figsize=(11.5,6.7),layout='constrained',sharey='row')
names=['current','lag','S1','S2','S4','S8','S16']
ticks=['Atual','Defasado']+names[2:]
lengths=[2,4,8,16,32,64]
colors=['#244566','#aa4723','#838990','#5f8098','#107a64','#69488e','#9d7919']
for j,mode in enumerate(('abrupt','gradual')):
    ax=axs[0,j]
    ax.set_title(['Mudanças abruptas','Rampas de quatro lotes'][j],loc='left',weight='bold')
    for i,arm in enumerate(names):
        r=data[mode,0,'transition',arm]
        selection=float(r['selection_us'])
        cost=float(r['regret_us'])
        ax.bar(i,cost,color=colors[i],alpha=.35,width=.74)
        ax.bar(i,selection,color=colors[i],width=.74)
        ax.text(i,cost+2,f'{cost:.0f}',ha='center',fontsize=9)
        low=axs[1,j]
        y=[float(data[mode,d,'all',arm]['Mps']) for d in lengths]
        low.plot(range(6),y,color=colors[i],marker='o',markersize=4,lw=2 if i<2 else 1.4,
                 label=ticks[i],ls='-' if i<2 else '--')
    ax.set_xticks(range(7),ticks)
    ax.margins(y=.16)
    low.set_xticks(range(6),lengths)
    low.set_xlabel('Lotes por platô')
    for a in [ax,low]:
        a.spines[['top','right']].set_visible(False)
        a.grid(axis='y',alpha=.15)
axs[0,0].set_ylabel('Arrependimento médio (µs/lote)')
axs[1,0].set_ylabel('Milhões de decisões/s')
fig.suptitle('H16K1 na L4  •  65.536 decisões por lote\nTransições no topo (parte escura = custo da escolha) e sequência completa abaixo',fontsize=13)
fig.savefig('hybrid.png',dpi=150)
