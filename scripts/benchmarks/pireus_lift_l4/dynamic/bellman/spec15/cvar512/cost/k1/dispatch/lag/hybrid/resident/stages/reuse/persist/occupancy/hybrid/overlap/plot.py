import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('summary.csv') as f:
    rows={(r['group'],r['arm']):r for r in csv.DictReader(f)}
fig,(a,b)=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
arms=['Current','Concurrent','Lagged']
labels=['Atual','Antecipa B','Defasada']
colors=['#4b6580','#bc6128','#10796f']
for j,(arm,label,col) in enumerate(zip(arms,labels,colors)):
    for i,k in enumerate(['all','ramp']):
        speed=float(rows[k,arm]['Mps'])
        a.barh(i+.24*j,speed,height=.22,color=col,label=label if i==0 else None)
        a.text(speed-2,i+.24*j,f'{speed:.2f}',color='white',ha='right',va='center',weight='bold')
a.axvline(100,color='#384658',ls='--')
a.set_xlim(0,112)
a.set_xlabel('Milhões de decisões/s')
a.set_yticks([.24,1.24],['Todos','Rampas'])
a.set_title('Throughput com despacho e correção',loc='left',weight='bold')
a.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=3,frameon=False)
keys=['hold','BD','DB','all','ramp']
for i,k in enumerate(keys):
    v=float(rows[k,'Lagged']['saved_us'])
    b.barh(i,v,height=.6,color=colors[2] if v>0 else colors[1])
    b.text(v+(5 if v>0 else -5),i,f'{v:+.1f}',ha='left' if v>0 else 'right',va='center')
b.axvline(0,color='#384658',lw=.9)
b.set_yticks(range(len(keys)),['Sem troca','B → D','D → B','Todos','Rampas'])
b.margins(x=.23)
b.set_title('Economia líquida da defasada',loc='left',weight='bold')
b.set_xlabel('µs por lote frente ao atual · positivo é ganho')
for ax in (a,b):
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.invert_yaxis()
fig.savefig('overlap.png',dpi=125)
