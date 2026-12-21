"""Show the three targets and conditional throughput for the six launches."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

def load(path):
    with open(path) as f:
        return {(r['scope'],r['metric'],r['arm']):r for r in csv.DictReader(f)}

results=load('effects.csv')
results.update(load('stages.csv'))
labels=['Flow','Placebo','Event','Sync','Priority','Reserved']
fig,axes=plt.subplots(1,4,figsize=(13.2,4.9))
for ax,(scope,field,title,ref) in zip(axes,[
    ('BB','delta_us','B → B extra (µs)',5),
    ('BD','release','B → D release (µs)',41),
    ('BD','full_pct','All 464 cancelled (%)',100),
    ('all','Mps','M decisions/s',None)]):
    if ref is not None:
        ax.axvline(ref,color='#ae482b',lw=1.5,ls='--')
    for i,arm in enumerate(labels):
        row=results[scope,field,arm]
        x,lo,hi=[float(row[k]) for k in ('mean','lo','hi')]
        color=['#556071','#556071','#16766b','#16766b','#16766b','#16766b'][i]
        ax.errorbar(x,5-i,xerr=[[x-lo],[hi-x]],fmt='o',capsize=3,color=color)
        ax.annotate(f'{x:.2f}',(x,5-i),xytext=(0,8),textcoords='offset points',
                    ha='center',color=color,fontsize=9)
    ax.set_title(title,loc='left',weight='bold',fontsize=11)
    ax.set_yticks(range(5,-1,-1),labels if ax==axes[0] else ['']*6)
    ax.set_ylim(-.45,5.65)
    ax.grid(axis='y',alpha=.2)
    ax.tick_params(axis='y',length=0)
    ax.spines[['top','left','right']].set_visible(False)
    ax.margins(x=.18)
    ax.xaxis.set_major_locator(MaxNLocator(4))
fig.subplots_adjust(left=.09,right=.98,top=.815,bottom=.17,wspace=.20)
fig.text(.025,.93,'NVIDIA L4    /    Six Flow launch strategies',weight='bold',fontsize=16)
fig.text(.025,.045,'95% sequence bootstrap intervals. Dashed lines mark the targets. Release and cancellations use separate B → D replays. Throughput includes launch costs.',fontsize=10)
fig.savefig('six.png',dpi=160)
