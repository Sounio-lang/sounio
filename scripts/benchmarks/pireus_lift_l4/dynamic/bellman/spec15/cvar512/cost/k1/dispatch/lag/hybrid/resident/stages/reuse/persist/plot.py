"""Render calibration and held-out event times on separate scales."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('calibration.csv') as f:
    score = [float(r['mean_us']) for r in csv.DictReader(f)]
with open('summary.csv') as f:
    test = {(r['kind'],r['arm']):float(r['us']) for r in csv.DictReader(f)}
fig,(a,b) = plt.subplots(1,2,figsize=(11,4),layout='constrained')
a.plot(range(9),score,'o-',color='#375977')
k = score.index(min(score))
a.scatter(k,score[k],s=100,color='#b85019',zorder=3)
a.annotate(f'Limiar {k}',(k,score[k]),xytext=(-10,25),textcoords='offset points',
           ha='center',color='#b85019',weight='bold')
a.set_xticks(range(9))
a.set_xlabel('Warps economizados para compactar')
a.set_ylabel('µs por lote')
a.set_title('Calibração · 250 lotes',loc='left',weight='bold')
for j,(key,label,color) in enumerate([('all','Todos','#375977'),('ramp','Rampas','#b85019')]):
    for i,arm in enumerate(['Fused','RegB','RegD','Reg']):
        x = test[key,arm]
        b.barh(i+.35*j,x,height=.33,color=color,label=label if not i else None)
        b.text(x+6,i+.35*j,f'{x:.1f}',va='center',fontsize=9)
b.set_yticks([i+.175 for i in range(4)],['Fundida','Reg. B','Reg. D','Calibrada'])
b.invert_yaxis()
b.set_xlim(0,max(test.values())*1.09)
b.set_xlabel('µs por lote · menor é melhor')
b.set_title('Validação · 1.872 lotes',loc='left',weight='bold')
b.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2,frameon=False)
for ax in (a,b):
    ax.spines[['top','right']].set_visible(False)
fig.savefig('persist.png',dpi=125)
