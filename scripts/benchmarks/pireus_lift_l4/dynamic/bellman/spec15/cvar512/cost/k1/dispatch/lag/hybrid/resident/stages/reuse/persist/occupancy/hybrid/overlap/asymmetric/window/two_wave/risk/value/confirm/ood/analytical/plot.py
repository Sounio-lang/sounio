"""Paired improvements relative to frozen Value-W232."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('paired.csv') as f:
    effects={(r['arm'],r['group'],r['metric']):r for r in csv.DictReader(f)
             if r['ref']=='ValueW232'}
fig,axes=plt.subplots(1,3,figsize=(12,3.7),sharey=True)
for ax,(group,metric,label) in zip(axes,[('all','saved_us','Economia por lote (µs)'),
                                       ('all','gain_Mps','Ganho de vazão (M decisões/s)'),
                                       ('ramp','saved_us','Redução do arrependimento\nnas rampas (µs)')]):
    ax.axvline(0,color='#4d596a',linestyle='--',linewidth=1)
    for i,name in enumerate(['Distance','Speed','Crossing']):
        r=effects[name,group,metric]
        x,l,h=[float(r[k]) for k in ('estimate','lower','upper')]
        col='#087770' if l>0 else '#b54b2d' if h<0 else '#335883'
        ax.hlines(-i,l,h,color=col,lw=2)
        ax.scatter(x,-i,color=col,s=36,zorder=3)
        ax.annotate(f'{x:+.2f}',(x,-i),xytext=(0,9),textcoords='offset points',
                    ha='center',color=col,fontsize=10)
    ax.set_title(label,fontsize=11,pad=12)
    ax.set_yticks([0,-1,-2],['Distância','Velocidade','Tempo até cruzar'])
    ax.set_ylim(-2.45,.55)
    ax.tick_params(length=0,pad=6)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',alpha=.15)
    ax.margins(x=.15)
fig.text(.5,.04,'IC pareado de 95%   ·   Valores positivos favorecem a regra analítica frente ao Value-W232',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.12,1,1),w_pad=2)
fig.savefig('analytical.png',dpi=155)
