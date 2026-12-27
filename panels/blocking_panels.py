"""Reconstruct each paired comparison from the 4,200 individual draw records."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.patches import Rectangle


def summarize(data, blocked, method):
    d = pd.read_csv(data / 'draws.csv')
    d = d[(d.blocked == blocked) & (d.method == method)]
    assert not d.duplicated(['graph', 'draw', 'weight']).any()
    assert (d.groupby(['weight', 'graph']).size() == 5).all()
    d = d.assign(risk_pct=100*d.risk, success_pct=100*d.success)
    fields = ['steps', 'risk_pct', 'success_pct']
    graphs = d.groupby(['weight', 'graph'])[fields].mean()
    assert (graphs.groupby(level=0).size() == 10).all()
    s = graphs.groupby(level=0).agg(['mean', 'std'])
    s.columns = [a + '_' + ('sd' if b == 'std' else b) for a, b in s.columns]
    check = pd.read_csv(data / 'summary.csv')
    check = check[(check.blocked == blocked) & (check.method == method)].set_index('weight')
    np.testing.assert_allclose(s.values, check.loc[s.index, s.columns].values, atol=1e-12)
    return s.reset_index().assign(blocked=blocked, method=method)


def render(panel, data, out):
    i, j = divmod('ABCDEF'.index(panel[-1]), 2)
    blocked, method = (0, 5, 10)[i], ('ECM', 'SF-GPI')[j]
    s = summarize(data, blocked, method)
    s.to_csv(out / (panel + '.csv'), index=False)
    w, y, ys, r, rs = s[['weight', 'steps_mean', 'steps_sd', 'risk_pct_mean', 'risk_pct_sd']].values.T
    fig = plt.figure(figsize=(9/2.54, 6.06/2.54))
    ax = fig.add_axes([.212, .257, .528, .555])
    ax2 = ax.twinx()
    x=np.log10(np.maximum(1,w))
    x[0]=.08
    left,right=-.21,6.28
    ax.set_xlim(left,right)
    yr,yt,rmax=(10,40),np.arange(10,41,5),.18
    ax.set_ylim(yr);ax.set_yticks(yt)
    ax2.set_ylim(0,rmax);ax2.set_yticks(np.linspace(0,rmax,7))
    ax2.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.set_xticks([.08,1,2,3,4,5,6])
    ax.set_xticklabels(['$0$']+[r'$10^{%d}$'%v for v in range(1,7)])
    assert min(y-ys)>yr[0] and max(y+ys)<yr[1] and max(r+rs)<rmax and min(r-rs)>0
    for tick in yt:
        ax.hlines([tick,tick],[left,.70],[.37,right],color='#d5dfe6',linewidth=.5,zorder=-2)
    blue,orange='#1f77b4','#ff7f0e'
    for axis,col,v,sd,marker in [(ax,blue,y,ys,'o'),(ax2,orange,r,rs,'s')]:
        axis.fill_between(x,v-sd,v+sd,lw=0,color=col,alpha=.14)
        axis.plot(x,v,color=col,lw=1.05,marker=marker,ms=2.75,mew=.76,mfc='white',mec=col,zorder=3)
        axis.tick_params(axis='y',color=col,labelcolor=col,length=2.45,width=.65,direction='out',labelsize=9.0)
        axis.spines['top'].set_visible(False)
    ax.tick_params(axis='x',length=2.4,width=.6,direction='out',labelsize=9)
    ax.spines['left'].set_color(blue);ax.spines['right'].set_visible(False)
    ax2.spines['right'].set_color(orange);ax2.spines['left'].set_visible(False)
    ax2.spines['bottom'].set_visible(False)
    ax.set_ylabel('Avg. expected length\nof planned paths',color=blue,linespacing=1.15,fontsize=10)
    ax2.set_ylabel('Mean path accident\nchance (%)',color=orange,linespacing=1.15,fontsize=10)
    ax.set_xlabel('Safety modulation β' if method=='ECM' else 'Risk penalty λ',labelpad=2.2,fontsize=10)
    tr=ax2.get_xaxis_transform()
    ax2.add_patch(Rectangle((.37,-.012),.33,.024,facecolor='white',edgecolor='none',transform=tr,clip_on=False,zorder=5))
    for pos in [.37,.70]:
        ax2.plot([pos-.049,pos+.049],[-.016,.016],color='black',lw=.72,transform=tr,clip_on=False,zorder=6)
    label = 'no blocked nodes' if blocked == 0 else f'{blocked} blocked nodes'
    fig.text(.49, .95, f'{method} ({label})', ha='center', va='top', size=10, weight='bold')
    for ext in ('.pdf', '.png'):
        fig.savefig(out / (panel + ext), dpi=300, bbox_inches='tight', pad_inches=.06)
    plt.close(fig)
