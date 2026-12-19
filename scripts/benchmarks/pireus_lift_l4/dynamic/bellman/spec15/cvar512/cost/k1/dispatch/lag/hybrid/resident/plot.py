"""Plot paired selection and residual costs and complete schedule rates."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('summary.csv') as f:
    data={(r['mode'],int(r['dwell']),r['kind'],r['arm']):r for r in csv.DictReader(f)}
names=['Host128','Host4','GPU4','Hybrid']
labels=['Host 128','Host S4','GPU S4','GPU híbrido']
colors=['#285373','#cf682b','#09715f','#774b99']
lengths=[2,4,8,16,32,64]
fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained',sharey='row')
for j,mode in enumerate(['abrupt','gradual']):
    top,bot=ax[:,j]
    top.set_title(['Saltos abruptos','Rampas de quatro lotes'][j],weight='bold',loc='left')
    for i,name in enumerate(names):
        item=data[mode,0,'transition',name]
        total=float(item['regret_us'])
        sel=float(item['selection_us'])
        top.bar(i,total,color=colors[i],alpha=.33,width=.68)
        top.bar(i,sel,color=colors[i],width=.68)
        top.text(i,total+1,f'{total:.1f}',ha='center',fontsize=10)
        top.text(i,max(1,sel+1),f'{sel:.2f}',ha='center',fontsize=9,color='#16252c')
        y=[float(data[mode,d,'all',name]['Mps']) for d in lengths]
        bot.plot(range(6),y,marker='os^D'[i],color=colors[i],label=labels[i],lw=1.9,ms=5)
    top.set_xticks(range(4),labels)
    top.margins(y=.18)
    bot.set_xticks(range(6),lengths)
    bot.set_xlabel('Lotes por platô')
    for a in (top,bot):
        a.grid(axis='y',alpha=.16)
        a.spines[['top','right']].set_visible(False)
ax[0,0].set_ylabel('Arrependimento na transição (µs/lote)')
ax[1,0].set_ylabel('Sequência completa (M decisões/s)')
fig.suptitle('H16K1 na L4   •   65.536 decisões por lote\nCusto total acima das barras, custo de seleção na base e residual em tom claro',fontsize=13)
fig.savefig('resident.png',dpi=145)
