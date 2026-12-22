"""Compare publication, incremental cost and throughput on separate scales."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def load(name):
    with open(name) as f:
        return {(r['scope'],r['metric'],r['arm']):r for r in csv.DictReader(f)}

data=load('effects.csv')
data.update(load('stages.csv'))
arms=['Warp','Native','Fallback','GP2']
fig,axes=plt.subplots(1,3,figsize=(11,4.2))
for ax,(scope,key,title,target) in zip(axes,[
    ('BD','release','Publication (µs)',41),
    ('BB','delta_us','B → B vs Flow (µs)',5),
    ('all','Mps','M decisions/s',None)]):
    if target is not None:
        ax.axvline(target,ls='--',color='#b5532b',lw=1.4)
    for i,arm in enumerate(arms):
        r=data[scope,key,arm]
        value,lo,hi=[float(r[k]) for k in ('mean','lo','hi')]
        color='#135977' if i==0 else '#117462'
        ax.errorbar(value,3-i,xerr=[[value-lo],[hi-value]],color=color,capsize=4,fmt='o')
        ax.annotate(f'{value:.2f}',(value,3-i),xytext=(0,10),textcoords='offset points',
                    ha='center',fontsize=10,color=color)
    ax.set_title(title,loc='left',weight='bold',fontsize=11)
    ax.set_yticks([3,2,1,0],['Frozen Warp','Native','Fallback','GP2 original'] if ax==axes[0] else ['']*4)
    ax.set_ylim(-.45,3.6)
    ax.grid(axis='y',alpha=.2)
    ax.tick_params(axis='y',length=0)
    ax.spines[['top','left','right']].set_visible(False)
    ax.margins(x=.18)
fig.subplots_adjust(left=.14,right=.98,top=.76,bottom=.20,wspace=.23)
fig.text(.035,.912,'NVIDIA L4   /   Madaros GP2 + Warp',weight='bold',fontsize=16)
fig.text(.035,.05,'95% sequence bootstrap intervals. Dashed lines mark 41 µs and 5 µs. Publication uses separate timestamped B → D replays.',fontsize=9)
fig.savefig('native.png',dpi=160)
