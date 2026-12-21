"""Plot the verified holdout effects and marginal paired intervals."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('effects.csv') as f:
    data={(r['scope'],r['metric'],r['arm']):r for r in csv.DictReader(f)}
arms=['W0','W232','Flow','Adaptive']
fig,axes=plt.subplots(1,2,figsize=(9,3.6),sharey=True)
for ax,scope,metric,title in zip(axes,['all','ramp'],['Mps','regret_us'],
                                ['Decisions per second (M) ↑','Ramp regret per batch (µs) ↓']):
    for i,arm in enumerate(arms):
        r=data[scope,metric,arm]
        v,lo,hi=[float(r[k]) for k in ('estimate','lo','hi')]
        color='#087667' if i==3 else '#214767'
        ax.errorbar(v,3-i,xerr=[[v-lo],[hi-v]],color=color,capsize=4,fmt='o')
        ax.annotate(f'{v:.2f}',(v,3-i),xytext=(0,9),textcoords='offset points',
                    ha='center',fontsize=9,color=color)
    ax.set_yticks([3,2,1,0],arms)
    ax.set_ylim(-.5,3.65)
    ax.margins(x=.13)
    ax.set_title(title,fontsize=11,loc='left',weight='bold')
    ax.grid(axis='y',alpha=.18)
    ax.spines[['top','left','right']].set_visible(False)
    ax.tick_params(axis='y',length=0)
fig.subplots_adjust(left=.12,right=.96,bottom=.22,top=.78,wspace=.18)
fig.text(.03,.91,'Adaptive-22  /  L4 holdout',weight='bold',fontsize=14)
fig.text(.03,.04,'Value-only interventions  •  95% sequence bootstrap intervals  •  Adaptive includes GPU prediction and host readback',fontsize=9)
fig.savefig('adaptive.png',dpi=155)
