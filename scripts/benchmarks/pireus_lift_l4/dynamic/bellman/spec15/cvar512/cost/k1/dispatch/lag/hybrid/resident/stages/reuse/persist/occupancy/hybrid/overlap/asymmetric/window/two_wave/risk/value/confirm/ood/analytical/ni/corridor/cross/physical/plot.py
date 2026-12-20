"""Render the paired stage timings and factorial effects from the receipt."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
with open('effects.csv') as file:
    data={(r['metric'],r['term']):[float(r[k]) for k in ('mean','lower','upper')]
          for r in csv.DictReader(file) if r['scope']=='all'}
fig,(a,b)=plt.subplots(1,2,figsize=(11,4.2))
for i,key in enumerate(['0','232']):
    left=0
    for tag,color,title in [('first_wave','#186780','Primeira onda'),('resume','#cb7934','Retomada'),('other','#b7c9cd','Outros')]:
        value=(data['profile_total_'+key,'average'][0]-left if tag=='other' else data[tag+'_'+key,'average'][0])
        a.barh(i,value,left=left,height=.47,color=color,label=title if not i else None)
        if value>80:a.text(left+value/2,i,f'{value:.1f}',ha='center',va='center',color='white',weight='bold')
        left+=value
    a.text(left+20,i,f'{left:.1f}',va='center')
a.set_xlim(0,1240)
a.set_yticks([0,1],['W0','W232'])
a.set_ylim(1.64,-.63)
a.legend(loc='lower left',ncol=3,fontsize=8,frameon=False)
a.set_title('Latência instrumentada por lote (µs)')
a.set_xticks([])
b.axvline(0,ls='--',color='#92a4a8')
for i,k in enumerate(['arms','reps','load','arms:reps','arms:load','reps:load','arms:reps:load']):
    x,l,h=data['cost',k]
    color='#186780' if l>0 or h<0 else '#747f84'
    b.hlines(-i,l,h,color=color,lw=2)
    b.scatter(x,-i,color=color,s=24)
    b.text(h+.1,-i,f'{x:+.2f}',va='center',fontsize=9)
b.set_yticks(range(0,-7,-1),['Braços','Repetições','Carga','Braços × rep.','Braços × carga','Rep. × carga','Três fatores'])
b.set_xlim(-1.4,4.5)
b.set_title('Efeito sobre W232 − W0 (µs) · IC95%')
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=5)
fig.text(.5,.035,'L4 · 2.939 lotes B → B · A sonda se sobrepõe à primeira onda. Os efeitos usam passagens sem eventos intermediários.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.09,1,.99))
fig.savefig('physical.png',dpi=150)
