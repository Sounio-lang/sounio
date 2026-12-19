"""Draw total cost and path regret on the long plateaus."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from statistics import mean

with open("batches.csv") as f:
    rows=[r for r in csv.DictReader(f) if r['dwell']=='12' and int(r['phase'])>0]
labels=['Sonda atual','Defasado','Defasado com histerese']
colors=['#304a76','#188368','#c14d25']
fig,axes=plt.subplots(1,2,figsize=(11.4,4.4),layout='constrained',sharey=True)
for ax,change,title in zip(axes,['density','grouping'],['Mudança de densidade','Mudança de agrupamento']):
    phases={r['phase'] for r in rows if r['kind']==change}
    for k,(arm,label,c) in enumerate(zip(['current','lag','hysteresis'],labels,colors)):
        def relative(r):
            return 100*(float(r[arm])/float(r['oracle'])-1)
        ys=[mean(relative(r) for r in rows if int(r['age'])==i and r['phase'] in phases) for i in range(12)]
        ax.plot(range(1,13),ys,label=label,color=c,marker=['o','s','^'][k],ms=4,lw=1.8,ls=['-','--',':'][k])
    ax.set_title(title,loc='left',fontsize=12)
    ax.set_xlabel("Lote após a mudança")
    ax.set_xticks(range(1,13))
    ax.grid(axis='y',alpha=.24)
    ax.spines[['right','top']].set_visible(False)
    ax.yaxis.set_major_formatter(PercentFormatter(100,0))
axes[0].set_ylabel('Excesso médio de tempo sobre o melhor entre B e D')
fig.suptitle('H16K1 na L4   |   Platôs de 12 lotes, mesmo peso por mudança e tamanho de lote',fontsize=13)
axes[1].legend(frameon=False,fontsize=9)
fig.savefig("transitions.png",dpi=145)
