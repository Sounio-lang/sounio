"""Optional figure from report.py output."""
import csv
import matplotlib.pyplot as plt

with open('resources.csv') as f:
    arms = list(csv.DictReader(f))
with open('paired.csv') as f:
    rates = {r['arm']: r for r in csv.DictReader(f) if r['metric']=='wall_Mps'}

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.9), sharey=True)
fig.subplots_adjust(left=.09, right=.95, top=.78, bottom=.18, wspace=.14)
fig.text(.09,.91,'Flow16 on NVIDIA L4   /   1,935 matched batches',fontsize=16,weight='bold')
fig.text(.09,.84,'L   delayed loads       R   rematerialization       P   fixed 16-sample prefix',fontsize=11)
for ax in (left, right):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.grid(axis='x', color='#e5eaf0')
    ax.set_axisbelow(True)
left.set_yticks(range(8),[r['arm'] for r in arms])
left.invert_yaxis()
left.set_title('Spill stores + loads   /   static bytes',loc='left',fontsize=11)
right.set_title('Throughput gain   /   M decisions per second',loc='left',fontsize=11)
right.axvline(0,color='#8292a0',lw=1)
for y, row in enumerate(arms):
    color = '#08796d' if y>=4 else '#365b8b'
    total = int(row['stores'])+int(row['loads'])
    left.barh(y,total,height=.53,color=color)
    left.text(total+26,y,str(total),va='center',fontsize=10)
    if y:
        r = rates[row['arm']+'-Base']
        right.plot([float(r['lo']),float(r['hi'])],[y,y],lw=2,color=color)
        right.scatter(float(r['estimate']),y,color=color,s=40)
    else:
        right.text(0,y,'  Reference',va='center')
left.set_xlim(0,1720)
fig.text(.09,.035,'Intervals show paired 95% bootstrap estimates by sequence. Spill bytes come from ptxas.',fontsize=10)
fig.savefig('flow.png',dpi=150)
