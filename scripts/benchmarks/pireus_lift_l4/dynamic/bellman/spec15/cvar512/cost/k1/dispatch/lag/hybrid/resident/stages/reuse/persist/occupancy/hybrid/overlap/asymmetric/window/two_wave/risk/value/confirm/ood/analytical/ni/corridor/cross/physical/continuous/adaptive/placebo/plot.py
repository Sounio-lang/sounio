"""Visual summary of paired primary contrasts and diagnostic replays."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def load(name):
    with open(name) as f:
        return {(r['scope'],r['metric'],r['arm']):r for r in csv.DictReader(f)}

effects=load('effects.csv')
stages=load('stages.csv')
fig,axes=plt.subplots(1,3,figsize=(11.9,4.4))
labels=['Flow','Flow + placebo','Replay','Online']
arms=['Flow','FlowP','Replay','Online']
for ax,source,key,title in zip(axes,[effects,stages,stages],
                               ['latency_us','release','cancelled'],
                               ['Primary latency (µs)','Probe release (µs)','Cancelled blocks (of 464)']):
    for i,arm in enumerate(arms):
        row=source['FlowBD',key,arm]
        x,lo,hi=[float(row[k]) for k in ('mean','lo','hi')]
        color='#11665e' if i%2 else '#344f79'
        ax.errorbar(x,3-i,xerr=[[x-lo],[hi-x]],fmt='o',capsize=4,color=color)
        ax.annotate(f'{x:.1f}',(x,3-i),xytext=(0,10),textcoords='offset points',
                    ha='center',color=color,fontsize=10)
    ax.set_title(title,loc='left',weight='bold',fontsize=11)
    ax.set_yticks([3,2,1,0],labels if ax==axes[0] else ['']*4)
    ax.set_ylim(-.45,3.6)
    ax.grid(axis='y',alpha=.2)
    ax.tick_params(axis='y',length=0)
    ax.spines[['left','top','right']].set_visible(False)
    ax.margins(x=.18)
fig.subplots_adjust(left=.135,right=.975,top=.76,bottom=.22,wspace=.18)
fig.text(.035,.915,'Same Flow worker   /   B → D on NVIDIA L4',weight='bold',fontsize=15)
fig.text(.035,.837,'Frozen Adaptive-22 chose Flow in all '+row['n']+' batches. Green arms run the predictor and wait for the result.',fontsize=10)
fig.text(.035,.055,'Paired sequence bootstrap, 95% intervals. Release is relative to first worker entry. The two right panels use separate instrumented replays.',fontsize=9)
fig.savefig('placebo.png',dpi=150)
