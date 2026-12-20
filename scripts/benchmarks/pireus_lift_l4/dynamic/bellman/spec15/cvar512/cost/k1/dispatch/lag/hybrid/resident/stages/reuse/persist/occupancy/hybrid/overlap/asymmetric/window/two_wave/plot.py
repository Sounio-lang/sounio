"""Plot the fixed schedule with startup hints excluded from transitions."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('summary.csv') as source:
    measures={(r['group'],r['arm']):r for r in csv.DictReader(source)}
names=['Lagged','W32','W58','W116','W232','W464']
fig,axes=plt.subplots(2,2,figsize=(11,7))
for ax,(group,metric,title) in zip(axes.flat,[
    ('BD_real','vs_serial_us','B → D  ·  custo extra sobre serial (µs)'),
    ('BB_real','vs_serial_us','B → B  ·  custo extra sobre serial (µs)'),
    ('all','Mps','Vazão global (M decisões/s)'),
    ('ramp','total_us','Arrependimento total nas rampas (µs)')]):
    values=[float(measures[group,name][metric]) for name in names]
    bars=ax.bar(names,values,color=['#405575']+['#13867a']*5,width=.68)
    ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    ax.axhline(100 if metric=='Mps' else 0,color='#994021',linestyle='--',lw=1)
    ax.set_title(title,loc='left',fontsize=12,pad=10)
    ax.margins(y=.2)
    ax.spines[['top','right','left']].set_visible(False)
    ax.grid(axis='y',alpha=.15)
    ax.set_axisbelow(True)
fig.tight_layout(h_pad=2,w_pad=2)
fig.savefig('waves.png',dpi=150)
