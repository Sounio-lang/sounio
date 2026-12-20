"""Paired response contrasts with marginal 95% intervals."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('estimates.csv') as file:
    data={(r['term'],r['metric']):[float(r[k]) for k in ('estimate','lower','upper')]
          for r in csv.DictReader(file)}
fig,axes=plt.subplots(1,2,figsize=(10,3.65),sharey=True)
terms=['panel','protocol','interaction','protocol_44277','protocol_44507']
labels=['Painel 44507 − 44277','Protocolo 10 − 4','Interação','10 − 4 no painel 44277','10 − 4 no painel 44507']
for ax,(metric,title) in zip(axes,[('ramp_excess_us','Excesso de arrependimento (µs/lote)'),
                                   ('change_pct','Vazão relativa (pontos percentuais)')]):
    ax.axvline(0,color='#555555',ls='--',lw=1)
    ax.axhline(-2.5,color='#cccccc',lw=.8)
    for i,t in enumerate(terms):
        v,lo,hi=data[t,metric]
        col='#276982' if i<3 else '#855234'
        ax.hlines(-i,lo,hi,lw=2,color=col)
        ax.plot(v,-i,'o',ms=6,color=col)
        ax.annotate(f'{v:+.3f}',(v,-i),xytext=(0,6),textcoords='offset points',
                    ha='center',color=col,fontsize=9)
    ax.set_ylim(-4.5,.7)
    ax.set_yticks(range(0,-5,-1),labels)
    ax.set_title(title,fontsize=11)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.margins(x=.13)
fig.text(.5,.04,'Distance em relação ao Value-W232  ·  IC pareado de 95%  ·  L4, job 44733',ha='center')
fig.tight_layout(rect=(0,.1,1,1))
fig.savefig('effects.png',dpi=150)
