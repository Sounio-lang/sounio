"""Draw the C tradeoffs from the compact receipt."""
import csv
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter

with open('metrics.csv') as src:
    rows={r['arm']:r for r in csv.DictReader(src) if r['event']=='C'}
fig,axes=plt.subplots(1,3,figsize=(12,4.15))
fig.subplots_adjust(top=.72,bottom=.19,left=.065,right=.98,wspace=.32)
fig.text(.03,.915,'Risco e custo dos vetos no regime C',size=17,weight='bold',color='#172f45')
fig.text(.03,.835,'512 painéis inéditos   /   Menor é melhor em cada gráfico',size=11,color='#426076')
for ax,metric,title in zip(axes,['ES99_harm','mean_regret','false'],
                             ['ES99 do dano','Arrependimento médio','Falsos vetos adicionais']):
    for h,color,marker in [(8,'#006d77','o'),(16,'#b43e14','s')]:
        vals=[float(rows[f'H{h}K{k}'][metric]) for k in [1,2,4,8,16]]
        ax.plot(range(5),vals,color=color,lw=2,marker=marker,label=f'{h} passos')
    ax.axhline(float(rows['Both'][metric]),color='#5c6874',ls='--',lw=1.3,label='Dois vetos sem CVaR')
    ax.set_xticks(range(5),[1,2,4,8,16])
    ax.set_xlabel('Número de piores cenários',fontsize=9)
    ax.set_title(title,fontsize=11,weight='bold',pad=10)
    ax.spines[['right','top','left']].set_visible(False)
    ax.yaxis.set_major_locator(MaxNLocator(5,integer=metric=='false'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'.replace('.',',')))
    ax.grid(axis='y',color='#e3e9ec')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5,labelsize=9)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper right',
           bbox_to_anchor=(.985,.96),ncol=3,frameon=False,fontsize=10)
fig.savefig('tradeoffs.png',dpi=160)
