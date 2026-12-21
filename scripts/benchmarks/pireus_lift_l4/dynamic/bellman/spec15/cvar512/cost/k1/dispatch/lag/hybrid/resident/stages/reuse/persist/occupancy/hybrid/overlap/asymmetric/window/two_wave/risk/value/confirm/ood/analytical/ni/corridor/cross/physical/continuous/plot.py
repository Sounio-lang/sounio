"""Chart costs relative to W0 from the verified paired estimates."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('effects.csv') as f:
    data = {(r['scope'],r['path'],r['arm']):r for r in csv.DictReader(f)}

fig, axes = plt.subplots(1,3,figsize=(11,4.3),sharey=True)
arms = ['W232','Resident','Flow']
for ax, title, path in zip(axes,['B → B','B → D','Observed mix'],['BB','BD','mix']):
    ax.axvline(0,color='#8795a3',lw=1)
    if path=='BB':
        ax.axvline(30,color='#b85724',lw=1.3,ls='--')
    for scope, offset, color in [('all',0.13,'#194869'),('ramp',-0.13,'#008377')]:
        for i, arm in enumerate(arms):
            row = data[scope,path,arm]
            x, lo, hi = [float(row['minus_W0'+k]) for k in ('','_lo','_hi')]
            ax.errorbar(x,2-i+offset,xerr=[[x-lo],[hi-x]],fmt='o',ms=5,
                        color=color,capsize=4,label=scope if not i else None)
            ax.annotate(f'{x:+.1f}',(x,2-i+offset),xytext=(0,8 if offset>0 else -14),
                        textcoords='offset points',ha='center',fontsize=9,color=color)
    ax.set_title(title,loc='left',weight='bold')
    ax.set_yticks([2,1,0],arms)
    ax.set_ylim(-.55,2.55)
    ax.margins(x=.22)
    ax.spines[['top','left','right']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.grid(axis='y',alpha=.18)
    ax.set_xlabel('Δ latency vs W0 (µs)')
fig.subplots_adjust(left=.10,right=.98,bottom=.20,top=.78,wspace=.16)
fig.text(.03,.91,'L4   /   W232 scheduling costs',fontsize=15,weight='bold')
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper right',ncol=2,frameon=False)
fig.text(.03,.035,'Negative = faster     •     Paired 95% intervals     •     Dashed line = +30 µs target in B → B     •     Independent x scales',fontsize=10)
fig.savefig('cost.png',dpi=165)
