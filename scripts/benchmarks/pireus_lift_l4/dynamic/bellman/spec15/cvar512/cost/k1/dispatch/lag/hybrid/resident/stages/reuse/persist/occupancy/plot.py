"""Plot the paired speed comparison and register residency tradeoff."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

with open('summary.csv') as f:
    data = {r['arm']:r for r in csv.DictReader(f) if r['kind']=='all'}
fig,(ax,oc) = plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
caps = [96,128,160,192,224]
baseline = float(data['Fused']['Mps'])
ax.axhline(baseline,color='#384254',linestyle='--',label=f'Fundida {baseline:.2f}')
for threads,color,marker in [(64,'#13776d','o'),(128,'#cc6318','s'),(256,'#4268a7','^')]:
    rows = [data[f'T{threads}_16_{c}'] for c in caps]
    for a,key in ((ax,'Mps'),(oc,'clock_subset_pct')):
        a.plot(caps,[float(r[key]) for r in rows],color=color,marker=marker,
               lw=2,ms=6,label=f'{threads} threads')
    if threads!=128:
        oc.plot(caps,[float(r['potential_pct']) for r in rows],
                color=color,ls=':',lw=1.6)
ax.set_title('Throughput nos 1.872 lotes',loc='left',weight='bold')
ax.set_ylabel('Milhões de decisões/s')
ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.17),frameon=False)
oc.set_title('Residência dos warps · 250 lotes',loc='left',weight='bold')
oc.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:.0f}%'))
oc.set_ylim(0,46)
oc.axhline(float(data['Fused']['clock_subset_pct']),color='#384254',ls='--')
oc.text(.5,-.23,'Linhas contínuas medidas por timestamps\nPontilhadas indicam o limite CUDA (64 e 128 coincidem)',
        transform=oc.transAxes,ha='center',va='center',fontsize=9)
for a in (ax,oc):
    a.set_xticks(caps)
    a.set_xlabel('Registradores por thread')
    a.spines[['top','right']].set_visible(False)
    a.grid(axis='y',alpha=.2)
fig.savefig('occupancy.png',dpi=130)
