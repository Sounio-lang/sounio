"""Run inside the disagreements receipt after decompose.py."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.colors import TwoSlopeNorm

data=pd.read_csv('ramp.csv')
data=data[data.action=='Value_only']
fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.7),gridspec_kw={'width_ratios':[1,1.25]})
rows=data[data.dimensions=='family'].set_index('family').reindex(
    ['density','boundary','grouping','reversal','sparse']).fillna(0)
ax.axvline(0,color='#394444',lw=.9)
for key,c,label in [('BD','#08776d','B → D'),('BB','#b75033','B → B')]:
    ax.barh(range(5),rows[key+'_contribution'],height=.5,color=c,label=label)
for i,v in enumerate(rows.contribution_us):
    ax.text(6.1,i,f'{v:+.2f}',va='center',ha='left',weight='bold')
ax.set_yticks(range(5),['Densidade','Fronteira','Agrupamento','Inversão','Esparsa'])
ax.set_xlim(-4,8.5)
ax.invert_yaxis()
ax.legend(ncol=2,frameon=False,loc='lower left')
ax.set_title('Contribuição por transição e saldo (µs)',pad=14)
table=data[data.dimensions=='density+grouping'].pivot(index='density',columns='grouping',values='contribution_us').reindex(range(20,100,10))
bx.imshow(table,cmap='BrBG',norm=TwoSlopeNorm(0,-1.3,3.9),aspect='auto')
for i,j in np.ndindex(table.shape):
    v=table.iloc[i,j]
    bx.text(j,i,'—' if np.isnan(v) else f'{v:+.2f}',ha='center',va='center',color='white' if v>2 else '#182425')
bx.set_xticks(range(4),['0–25%','25–50%','50–75%','75–100%'])
bx.set_yticks(range(8),[f'{i}–{i+10}%' for i in range(20,100,10)])
bx.set_ylabel('Densidade')
bx.set_xlabel('Agrupamento')
bx.set_title('Contribuição por faixa do lote atual (µs)',pad=14)
for a in (ax,bx):
    a.spines[:].set_visible(False)
    a.tick_params(length=0,pad=5)
fig.suptitle('Intervenções exclusivas do Value-W232 nos 4.800 lotes de rampa',weight='bold',fontsize=14)
fig.text(.5,.035,'Valores positivos favorecem Value. Traço indica ausência de intervenções exclusivas. Nenhuma intervenção exclusiva abaixo de 20% de densidade.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.07,1,.96),w_pad=3)
fig.savefig('breakdown.png',dpi=145)
