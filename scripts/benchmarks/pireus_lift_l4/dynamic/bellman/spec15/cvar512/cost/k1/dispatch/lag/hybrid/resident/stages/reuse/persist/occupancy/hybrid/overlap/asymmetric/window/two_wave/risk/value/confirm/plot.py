"""Plot paired effects, in favorable direction for all three metrics."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

with open('paired.csv') as f:
    effects={(r['arm'],r['ref'],r['group'],r['metric']):r for r in csv.DictReader(f)}
fig,axes=plt.subplots(1,3,figsize=(12.4,5.4),sharey=True)
refs=['Lagged','Masked','Risk232']
colors=['#335883','#c55222','#087770']
names=['Value10','Value20','Value30','ValueW232']
for ax,(group,metric,title) in zip(axes,[
    ('all','saved_us','Economia por lote (µs)'),
    ('all','gain_Mps','Ganho de vazão (M decisões/s)'),
    ('ramp','saved_us','Redução do arrependimento\nnas rampas (µs)')]):
    ax.axvline(0,color='#4d596a',linestyle='--',linewidth=1)
    for i,name in enumerate(names):
        if i%2==0:
            ax.axhspan(2.52-i,3.48-i,color='#edf2f6',zorder=-1)
        for j,ref in enumerate(refs):
            r=effects[name,ref,group,metric]
            x,l,h=[float(r[k]) for k in ('estimate','lower','upper')]
            y=3-i+(.22-j*.22)
            ax.hlines(y,l,h,color=colors[j],lw=2)
            ax.scatter(x,y,color=colors[j],s=32,zorder=3)
    ax.set_title(title,fontsize=11,pad=12)
    ax.set_yticks(range(3,-1,-1),['Value-10','Value-20','Value-30','Value-W232'])
    ax.set_ylim(-.5,3.5)
    ax.tick_params(length=0,pad=6)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',alpha=.15)
fig.legend(handles=[Line2D([0],[0],marker='o',color=c,label='vs. '+k) for k,c in zip(['Lagged','Masked','Risk-W232'],colors)],
           loc='upper center',ncol=3,frameon=False)
fig.text(.51,.035,'IC pareado de 95%   ·   Valores positivos favorecem Value   ·   48 sequências, 24 com rampas',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.08,1,.91),w_pad=2)
fig.savefig('confirmation.png',dpi=165)
