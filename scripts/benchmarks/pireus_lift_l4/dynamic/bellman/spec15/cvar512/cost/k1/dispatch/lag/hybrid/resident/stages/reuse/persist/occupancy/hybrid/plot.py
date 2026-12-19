"""Render paired elapsed times and the live dispatch contrast."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('summary.csv') as f:
    rows={(r['group'],r['arm']):float(r['mean_us']) for r in csv.DictReader(f)}
with open('costs.csv') as f:
    cost={r['group']:r for r in csv.DictReader(f)}
fig,(ax,c)=plt.subplots(1,2,figsize=(11.8,4.7),layout='constrained')
groups=['all','B','D','ramp']
labels=['Todos','Rota B','Rota D','Rampas']
for j,(key,name,color) in enumerate([('Fused','GPU4 fundida','#536983'),
                                      ('Persistent','Persistente','#b96228'),
                                      ('Hybrid','Híbrido','#0b806c')]):
    for i,g in enumerate(groups):
        t=rows[g,key]
        ax.barh(i+j*.25,t,height=.23,color=color,label=name if i==0 else None)
        ax.text(t+8,i+j*.25,f'{t:.1f}',va='center',fontsize=8)
ax.set_yticks([i+.25 for i in range(4)],labels)
ax.set_xlim(0,max(rows.values())*1.11)
ax.set_title('Latência por lote de 65.536 decisões',loc='left',weight='bold')
for i,g in enumerate(groups):
    probe=float(cost[g]['probe_us'])
    extra=float(cost[g]['guard_us'])
    c.barh(i,probe,color='#396788',height=.52,label=None if i else 'Sonda e resets')
    c.barh(i,extra,left=probe,color='#d89d52',height=.52,label=None if i else 'Custo restante')
    c.text(probe+extra+0.7,i,f'{probe+extra:.2f}',va='center',fontsize=9)
c.set_xlim(0,max(float(cost[g]['dispatch_us']) for g in groups)*1.2)
c.set_yticks(range(4),labels)
c.set_title('Custo do despacho híbrido',loc='left',weight='bold')
for a in (ax,c):
    a.invert_yaxis()
    a.set_xlabel('µs por lote')
    a.tick_params(axis='y',length=0)
    a.spines[['left','top','right']].set_visible(False)
    a.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.14),frameon=False,fontsize=9)
fig.savefig('hybrid.png',dpi=130)
