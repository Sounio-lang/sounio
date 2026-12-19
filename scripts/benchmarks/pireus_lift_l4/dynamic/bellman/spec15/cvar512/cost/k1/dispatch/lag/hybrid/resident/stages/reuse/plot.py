"""Plot paired latency by route and nominal PTX payload."""
import csv
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('batches.csv') as f:
    rows = list(csv.DictReader(f))
with open('summary.csv') as f:
    totals = [row for row in csv.DictReader(f) if row['kind'] == 'all']

fig, (ax, mem) = plt.subplots(1, 2, figsize=(11.5, 4.1), layout='constrained')
groups = [rows, *[[r for r in rows if r['sampled'] == r['exact'] == p] for p in '01'],
          [r for r in rows if r['kind'] == 'ramp']]
for arm, label, color, shift in [('Sample','128 lanes','#287a88',-.16),
                                 ('Common','Lote inteiro','#bd592a',.16)]:
    for j, g in enumerate(groups):
        delta = mean(float(r[arm])-float(r['Fused']) for r in g)
        ax.barh(j+shift, delta, height=.29, color=color, label=label if not j else None)
        ax.text(delta+(1 if delta>0 else -1), j+shift, f'{delta:+.1f}', va='center',
                ha='left' if delta>0 else 'right', fontsize=9)
ax.axvline(0, color='#394859', lw=.8)
ax.set_yticks(range(4), ['Todos','Ambos B','Ambos D','Rampas'])
ax.set_xlabel('Diferença média por lote (µs) · menor é melhor')
ax.set_title('Latência frente à GPU4 fundida', loc='left', weight='bold')
ax.margins(x=.23)
ax.set_xlim(min(-12,ax.get_xlim()[0]),max(12,ax.get_xlim()[1]))
for j, row in enumerate(totals):
    read, write = float(row['read_MiB']), float(row['write_MiB'])
    mem.barh(j, read, height=.54, color='#335779', label=None if j else 'Leitura')
    mem.barh(j, write, left=read, height=.54, color='#9eb9cd', label=None if j else 'Escrita')
    mem.text(read+write+1, j, f'{read+write:.2f}', va='center')
mem.set_yticks(range(3), ['Fundida','128 lanes','Lote inteiro'])
mem.set_xlim(0, max(float(row['total_MiB']) for row in totals)*1.18)
mem.set_title('Memória global no PTX', loc='left', weight='bold')
mem.set_xlabel('MiB lógicos por lote · sem contadores de DRAM')
for a in (ax, mem):
    a.invert_yaxis()
    a.spines[['top','right','left']].set_visible(False)
    a.tick_params(axis='y', length=0)
    a.legend(loc='upper center', bbox_to_anchor=(.5,-.19), ncol=2, frameon=False)
fig.savefig('reuse.png', dpi=145)
