"""Plot the two crossover checks from the receipt CSV files."""
import csv
import matplotlib.pyplot as plt

def read(name):
    with open(name+'.csv') as f:
        return {tuple(row[:-3]):tuple(map(float,row[-3:])) for row in list(csv.reader(f))[1:]}

e,r,v = map(read,['events','rates','value_swap'])
left = [
    ('All W0 · slot 1 − 0', e['prior_D','W0_only','s1-s0']),
    ('All W232 · slot 1 − 0', e['prior_D','W232_only','s1-s0']),
    ('Combined · slot 1 − 0', e['prior_D','decomposition','uniform_slot']),
    ('Balanced W232 − W0', e['prior_D','mixed_actions','W232-W0'])]
right = [
    ('Original slots',v['original',]),
    ('Swapped slots',v['reversed',]),
    ('Balanced pair',v['Value_vs_W0',]),
    ('All three slots',r['median','wall_us','Value-W0'])]
fig,axs=plt.subplots(1,2,figsize=(12,4.4))
fig.subplots_adjust(left=.18,right=.97,top=.74,bottom=.22,wspace=.62)
for ax,rows,title in zip(axs,[left,right],['Prior D · graph time (µs)','Value − W0 · wall time (µs)']):
    ax.axvline(0,color='#777777',lw=1)
    for i,(label,(x,lo,hi)) in enumerate(rows):
        color = '#14655e' if hi<0 else '#aa4922' if lo>0 else '#56667a'
        ax.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt='o',capsize=4,color=color,linewidth=2)
        ax.text(x,i-.18,f'{x:+.2f}',ha='center',va='bottom',fontsize=10,color=color)
    ax.set_yticks(range(4),[row[0] for row in rows])
    ax.set_ylim(3.38,-.74)
    ax.margins(x=.12)
    ax.tick_params(length=0,pad=6)
    ax.spines[:].set_visible(False)
    ax.set_title(title,loc='left',pad=12,fontsize=12)
fig.text(.025,.92,'Physical slot crossover  /  NVIDIA L4',size=15,weight='bold')
fig.text(.025,.05,'Job 52530    •    Paired 95% intervals across 192 sequences    •    Negative values indicate less time for the first condition.',size=10)
fig.savefig('slots.png',dpi=140)
