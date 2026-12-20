import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig,axes=plt.subplots(1,2,figsize=(11,4))
for ax,k,metric,title in zip(axes,['all','ramp'],['Mps','total_us'],
                              ['Vazão global (M decisões/s)','Arrependimento nas rampas (µs)']):
    for i,(prefix,c,label) in enumerate([('','#1f6979','Prospectivo'),('ablation/','#cf7038','Controle adicional')]):
        with open(prefix+'summary.csv') as src:
            rows=[r for r in csv.DictReader(src) if r['group']==k and r['arm']!='Serial']
        bars=ax.bar([j+(i-.5)*.42 for j in range(len(rows))],
                    [float(r[metric]) for r in rows],.40,label=label,color=c)
        ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
    ax.set_xticks(range(5),['Lagged','Risk32','Risk232','Adapt.','Mascarado'])
    ax.set_title(title,loc='left',fontsize=12)
    ax.margins(y=.2)
    ax.grid(axis='y',alpha=.15)
    ax.set_axisbelow(True)
    ax.spines[['top','right','left']].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
fig.tight_layout(rect=[0,0,1,.87])
fig.savefig('risk.png',dpi=150)
