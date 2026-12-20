"""Mean performance and paired regret on matched transitions."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('summary.csv') as f:
    rows={(r['group'],r['arm']):r for r in csv.DictReader(f)}
fig,axes=plt.subplots(1,3,figsize=(13,4.2),layout='constrained')
order=['Lagged','DOnly','Veto','Limited']
labels=['Defasada','Só D','Veto de B','Limitada']
colors=['#475f79','#b35c27','#72799f','#13796a']
for ax,g,key,title,unit in zip(axes,['all','BD','ramp'],['Mps','vs_serial_us','total_us'],
        ['Throughput geral','Transições B → D','Arrependimento nas rampas'],
        ['M decisões/s · maior é melhor','µs frente ao serial · menor é melhor','µs por lote · menor é melhor']):
    for i,name in enumerate(order):
        value=float(rows[g,name][key])
        ax.barh(i,value,height=.58,color=colors[i])
        ax.annotate(f'{value:.2f}',xy=(value,i),xytext=(13 if g=="all" else 5 if value>=0 else -5,0),
                    textcoords='offset points',ha='left' if value>=0 else 'right',va='center',fontsize=9)
    ax.set_title(title,loc='left',weight='bold',fontsize=12)
    ax.set_xlabel(unit,fontsize=10)
    ax.set_yticks(range(4),labels if g=='all' else ['']*4)
    ax.set_ylim(3.6,-.6)
    ax.margins(x=.23)
    ax.tick_params(axis='y',length=0)
    ax.spines[['top','right','left']].set_visible(False)
    if g=='all':
        ax.axvline(100,ls='--',color='#455768',lw=1)
    elif g=='BD':
        ax.axvline(0,color='#455768',lw=1)
    else:
        ax.axvline(float(rows[g,'Serial'][key]),ls='--',color='#455768',lw=1)
fig.savefig('asym.png',dpi=130)
