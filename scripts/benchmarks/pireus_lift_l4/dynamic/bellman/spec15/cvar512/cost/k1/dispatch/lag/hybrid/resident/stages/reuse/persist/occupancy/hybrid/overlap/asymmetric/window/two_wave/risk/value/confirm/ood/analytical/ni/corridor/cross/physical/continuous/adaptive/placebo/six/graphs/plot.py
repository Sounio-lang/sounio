"""Render the frozen joint screen as four aligned priority tables."""
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

with open('screen.csv') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==24
ref=float(rows[5]['Mps'])
fig,axes=plt.subplots(2,2,figsize=(11,7.5))
for ax,(key,title,target,fmt) in zip(axes.flat,[
    ('cost_hi','B → B upper 95% endpoint','< 5 µs',lambda r:f"{float(r['cost_hi']):.2f}"),
    ('release','B → D publication','≤ 41 µs',lambda r:f"{float(r['release']):.2f}"),
    ('full','Replays cancelling all 464 blocks','100%',lambda r:f"{100*int(r['full'])/int(r['replays']):.2f}%"),
    ('Mps','M decisions/s',f'> {ref:.2f} (D5)',lambda r:f"{float(r['Mps']):.2f}")]):
    ax.set_xlim(0,6)
    ax.set_ylim(4,0)
    ax.set_xticks([i+.5 for i in range(6)],['0','−1','−2','−3','−4','−5'])
    ax.set_yticks([i+.5 for i in range(4)],['Direct','Probe-first','Graph','Graph + early'])
    ax.tick_params(length=0,labelsize=9)
    ax.xaxis.tick_top()
    ax.set_title(title+'   /   '+target,fontsize=10.7,weight='bold',pad=13)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i,r in enumerate(rows):
        x,y=i%6,i//6
        passed={'cost_hi':float(r['cost_hi'])<5,'release':float(r['release'])<=41,
                'full':r['full']==r['replays'],'Mps':float(r['Mps'])>ref}[key]
        ax.add_patch(Rectangle((x,y),1,1,facecolor='#09685f' if passed else '#edf1f5',
                               edgecolor='white',lw=2))
        ax.text(x+.5,y+.5,fmt(r),ha='center',va='center',fontsize=9.5,
                color='white' if passed else '#25384d')
fig.subplots_adjust(left=.115,right=.975,top=.812,bottom=.109,wspace=.31,hspace=.47)
fig.text(.025,.938,'NVIDIA L4    /    Probe priority sweep',weight='bold',fontsize=17)
fig.text(.025,.893,'Columns show probe priority. Green indicates the panel target was met. D5 is direct launch at −5.',fontsize=10)
fig.text(.025,.037,'Cost is relative to direct launch at priority 0. Publication and cancellations use separate diagnostic replays. Rate colors use point estimates.',fontsize=9)
fig.savefig('graphs.png',dpi=160)
