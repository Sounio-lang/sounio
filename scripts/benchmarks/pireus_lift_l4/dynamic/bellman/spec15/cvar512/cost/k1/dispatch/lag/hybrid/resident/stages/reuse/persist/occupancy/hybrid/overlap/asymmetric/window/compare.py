"""Cross-check that only the four window kernels at each horizon changed."""
import csv
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(name, prefix=''):
    with open(prefix+name+'.csv') as f:
        return list(csv.DictReader(f))


def manifest(prefix):
    return {name:h for h,name in (s.split() for s in Path(prefix+'tested.sha').read_text().splitlines())}


a,b=manifest(''),manifest('immediate/')
assert a.keys()==b.keys()
assert {k for k in a if a[k]!=b[k]}=={f'W{w}_{n}.cubin' for w in (32,58,116,232) for n in (16,250)}
assert read('windowpanel')==read('windowpanel','immediate/')
before,after=read('batches'),read('batches','immediate/')
assert len(before)==len(after)==1872
for old,new in zip(before,after):
    for k in list(old)[:13]:
        assert old[k]==new[k]

names=['Lagged','Limited','W32','W58','W116','W232']
fig,axes=plt.subplots(2,2,figsize=(12,7.5))
for ax,(group,key,title) in zip(axes.flat,[
        ('BD','vs_serial_us','B → D   ·   extra time vs serial (µs)'),
        ('BB','vs_serial_us','B → B   ·   extra time vs serial (µs)'),
        ('ramp','total_us','Ramp regret incl. dispatch (µs)'),
        ('all','Mps','Throughput (M decisions/s)')]):
    for j,(prefix,label,color) in enumerate([('','Bounded polling','#b74d2e'),
                                             ('immediate/','Immediate release','#006c75')]):
        rows={r['arm']:r for r in read('summary',prefix) if r['group']==group}
        values=[float(rows[k][key]) for k in names]
        bars=ax.bar([i+(j-.5)*.4 for i in range(len(names))],values,.38,label=label,color=color)
        ax.bar_label(bars,fmt='%.1f' if key=='Mps' else '%.0f',fontsize=8,padding=3)
    ax.set_xticks(range(len(names)),names)
    ax.axhline(100 if key=='Mps' else 0,ls='--',color='#546170',lw=1)
    ax.margins(y=.2)
    ax.set_title(title,loc='left',fontsize=12)
    ax.spines[['top','right','left']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.15)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
fig.tight_layout(rect=[0,0,1,.93],h_pad=2)
fig.savefig('windows.png',dpi=150)
print('Matched workloads and unchanged control binaries verified')
for sample in (before,after):
    for k in ('BB','BD'):
        rows=[r for r in sample if r['transition']==k and not (int(r['phase'])==int(r['age'])==0)]
        print(k,'excluding initial hints',len(rows),[round(mean(float(r[name])-float(r['Serial']) for r in rows),2) for name in names])
