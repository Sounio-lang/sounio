"""Paired savings for the full schedule and for its gradual transitions."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

with open('paired.csv') as f:
    effects={(r['group'],r['ref']):r for r in csv.DictReader(f) if r['metric']=='saved_us'}
fig,axes=plt.subplots(1,2,figsize=(12,6.2))
refs=['Lagged','Masked','Risk232']
colors=['#335883','#c55222','#087770']
for ax,title,groups in zip(axes,['Todos os lotes','Somente rampas'],[
    [('all','Geral'),('density_all','Densidade'),('grouping_all','Agrupamento'),
     ('sparse_all','Baixa frequência'),('reversal_all','Reversões'),
     ('boundary_all','Oscilações'),('abrupt_all','Saltos')],
    [('ramp','Geral'),('ramp2','2 lotes'),('ramp4','4 lotes'),('ramp8','8 lotes'),('ramp16','16 lotes')]]):
    ax.axvline(0,color='#4d596a',linestyle='--',linewidth=1)
    for i,(key,label) in enumerate(groups):
        if i%2==0:
            ax.axhspan(-i-.48,-i+.48,color='#edf2f6',zorder=-1)
        for j,ref in enumerate(refs):
            r=effects[key,ref]
            x,l,h=[float(r[k]) for k in ('estimate','lower','upper')]
            y=-i+(.22-j*.22)
            ax.hlines(y,l,h,color=colors[j],lw=2)
            ax.scatter(x,y,color=colors[j],s=25,zorder=3)
    ax.set_title(title,loc='left',fontsize=12,pad=10)
    ax.set_yticks([-i for i in range(len(groups))],[v for k,v in groups])
    ax.set_ylim(.5-len(groups),.5)
    ax.tick_params(length=0,pad=6)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',alpha=.15)
fig.legend(handles=[Line2D([0],[0],marker='o',color=c,label='vs. '+k) for k,c in zip(['Lagged','Masked','Risk-W232'],colors)],
           loc='upper center',ncol=3,frameon=False)
fig.text(.51,.035,'Economia em µs por lote   ·   IC pareado de 95%   ·   Valores positivos favorecem Value-W232',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.08,1,.91),w_pad=2)
fig.savefig('transfer.png',dpi=155)
