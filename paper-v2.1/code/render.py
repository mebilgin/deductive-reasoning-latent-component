"""Generate every numeric table and figure from the aggregate JSON files."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
D=Path(__file__).resolve().parent/'generated'
def read(k):return json.loads((D/(k+'.json')).read_text())
a,b,c=[read(x) for x in ('transfer','secondary','additional')]
main=a['samples']['main'];lims=a['limits'];dirs=['S_T','T_S'];names=['S → T','T → S'];dirsT=[r'$S\to T$',r'$T\to S$']
def save(tag,txt): (D/(tag+'.tex')).write_text(txt+'\n',encoding='utf-8')
def f(x,n=3):return f'{x:.{n}f}'
def num(x,n=3):return '$'+f(x,n)+'$'
def ci(x,n=3):return '$['+r',\,'.join(f(y,n) for y in x)+']$'
def table(tag,fmt,header,rows):
    lines=[r'\begin{tabular}{@{}'+fmt+r'@{}}',r'\toprule',' & '.join(header)+r' \\',r'\midrule']
    for row in rows:lines.append(' & '.join(map(str,row))+r' \\' if isinstance(row,list) else row)
    lines += [r'\bottomrule',r'\end{tabular}'];save(tag,'\n'.join(lines))
vals={}
for j,k in enumerate(dirs):
    z=main[k];pref=['st','ts'][j]
    for m,t in [('fa3','Full'),('gain','Gain'),('baseline','Base'),('hidden','Hide'),('logr2_plus','Rt'),('over1','One'),('partial_gain','Adj'),('within_run_gain','Run'),('hemi_gain','Hemi'),('net_gain','Net'),('fa4','Four')]:vals[pref+t]=f(z[m])
    vals[pref+'Int']=ci(lims['main'][k]['gain']);vals[pref+'B']=f(z['acc_delta'],4)
vals.update(TotalTrials=f"{b['nmain']:,}",RTrows=f"{b['rt']['n']:,}",pcorr=f(b['corr_mean'][0]),
            pOmni=f(b['task_axis']['omnibus_p']),pProfile=f(b['task_axis']['profile_p']),
            minHolm=f(min(row['holm12'] for row in b['conditions'].values())),
            Traw=f(100*b['critical']['72']['all']['T'],2),Tcheck=f(100*b['critical']['70']['all']['T'],2))
save('scalars','\n'.join(r'\newcommand{\res'+key+'}{'+str(val)+'}' for key,val in vals.items()))
rows=[]
for title,ref,metric,dk in [('All parcels','FA1','fa3','diff1'),('Half masked','Mean','hidden','gain'),('Half masked','FA1','hidden','over1'),('Network masked','Mean','net_hidden','net_gain'),('Hemisphere masked','Mean','hemi_hidden','hemi_gain')]:
    for j,k in enumerate(dirs):
        z=main[k];rows.append([title if j==0 else '',dirsT[j],z['n'],num(z[metric]),ref,num(z[metric]-z[dk]),num(z[dk]),ci(lims['main'][k][dk])])
    rows.append(r'\addlinespace[3pt]')
table('main_results','llrrlrrr',['Target input','Train $\\to$ test','$n$','FA3','Ref.','Ref. $R^2$','$\\Delta R^2$','95\\% interval'],rows[:-1])
rows=[]
for label,m,ctrl,delta in [('Log RT ($R^2$)','logr2_plus','logr2_base','logdiff'),('Accuracy (Brier)','accplus','accbase','acc_delta'),('Answered (Brier)','respplus','respbase','resp_delta')]:
    for j,k in enumerate(dirs):
        z=main[k];n=3 if m=='logr2_plus' else 4
        rows.append([label if j==0 else '',dirsT[j],z['ntrials'] if m=='accplus' else z['nrt'],num(z[ctrl],n),num(z[m],n),num(z[delta],n),ci(lims['main'][k][delta],n)])
    rows.append(r'\addlinespace[3pt]')
table('readouts','llrrrrr',['Outcome','Direction','Trials','Design','+ FA3','Gain','95\\% interval'],rows[:-1])
rows=[]
for k,label in [('main','Main'),('paired','Both tasks'),('items70','70 items'),('items69','69 items'),('design','Motion + design only'),('old70','No FAIL person, 70 items'),('passonly','PASS only'),('correct','Correct only')]:
    g=a['samples'][k];rows.append([label,sum(z['ntrials'] for z in g.values()),'/'.join(str(g[d]['n']) for d in dirs)]+[num(g[d][h]) for h in ('fa3','row_centered','gain') for d in dirs])
table('sensitivity','lrrrrrrrr',['Selection','Trials','$n$','Full T','Full S','Ctr. T','Ctr. S','Gain T','Gain S'],rows)
rows=[]
for title,k in [('S vs. T','task'),('Three vs. two','load'),('Valid vs. invalid','validity'),('Negated vs. affirmative','polarity')]:
    for j in range(1,4):
        key=k+'_F'+str(j);x=b['conditions'][key];y=b['conditions70'][key]
        rows.append([title if j==1 else '','F'+str(j),num(x['mean']),num(x['paired_p']),num(x['holm12']),num(y['mean']),num(y['holm12'])])
    rows.append(r'\addlinespace[3pt]')
table('scores','llrrrrr',['Contrast','Axis','Mean','$p$','Holm $p$','Mean (70)','Holm (70)'],rows[:-1])
rows=[]
for key in ['72','70']:
    x=c['sphere']['8'][key]
    for j,reg in enumerate(['Left IFG','Left PPC','Right PPC']):rows.append([key if j==0 else '',reg]+[num(x[k][j]) for k in ('S','T','difference','interaction_p','interaction_holm','simple_holm')])
    rows.append(r'\addlinespace[3pt]')
table('regional','llrrrrrr',['Items','Region','S','T','S $-$ T','$p$','Holm $p$','Simple Holm'],rows[:-1])
rows=[]
for h,l in [('rt','Log RT'),('rt_correct','Log RT, correct'),('acc','Accuracy'),('acc_response','Accuracy, answered')]:
    for j,k in enumerate(['Syllogisms','Transitive']):
        z=b['item']['72'][k][h];rows.append([l if j==0 else '',k[0],z['n']]+[num(q)+' ('+f(se)+')' for q,se in zip(z['b'],z['se'])])
    rows.append(r'\addlinespace[3pt]')
table('associations','llrrrr',['Endpoint','Task','Trials','F1 (SE)','F2 (SE)','F3 (SE)'],rows[:-1])
rows=[]
for h,z in b['cv'].items():
    st=b['stability'];sp=b['split']['byrank'].get(h,{})
    rows.append([h,num(z['r2']),num(z['ll'],2)]+[num(st[g][h]['mean']) if h in st[g] else '---' for g in ('split_half','bootstrap')]+[num(sp[g]) if g in sp else '---' for g in ('S','T','cross')])
table('decomposition','rrrrrrrr',['Rank','Run $R^2$','Log $L$','Split','Boot.','S/S','T/T','S/T'],rows)
rows=[]
for typ,lab,scale in [('all','Accuracy (pp)',100),('answered','Answered (pp)',100),('RT','RT (ms)',1000)]:
    for item in ['72','70']:
        x=b['critical'][item][typ];rows.append([lab if item=='72' else '',item,x['n']]+[num(x[t]*scale,2 if scale==100 else 1) for t in ('S','T','interaction')]+[num(x['p'],4)])
table('critical','llrrrrr',['Measure','Items','$n$','S','T','T $-$ S','$p$'],rows)
rows=[]
for label,metric in [('Uniform','uniform'),('FA1','fa1'),('PCA3','pca3'),('FA3','fa3'),('FA4','fa4'),('Within-task FA3','within'),('Random subspace','random')]:rows.append([label]+[num(main[k][metric]) for k in dirs]);
table('controls','lrr',['Full reconstruction']+dirsT,rows)
rows=[]
for tag,label in [('main','Main'),('paired','Both tasks')]:
    for j,k in enumerate(dirs):
        z=a['samples'][tag][k];rows.append([label if j==0 else '',dirsT[j],num(z['fa3']),ci(lims[tag][k]['fa3']),num(z['gain']),ci(lims[tag][k]['gain']),str(z['gain_positive'])+'/'+str(z['n'])])
table('paired','llrrrrr',['Selection','Task','Full $R^2$','95\\% interval','Gain','95\\% interval','Positive'],rows)
ink='#142e40';teal='#007973';rust='#aa4820';cols=[teal,rust];neutral='#516474';grid='#dfe6ea'
plt.rcParams.update({'pdf.fonttype':42,'font.size':9.3,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.edgecolor':grid,'axes.labelcolor':ink,'text.color':ink,'xtick.color':neutral,'ytick.color':ink,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlesize':10.2})
def figout(fig,tag):
    fig.savefig(D/(tag+'.pdf'),bbox_inches='tight',pad_inches=.06,metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
def axes(ax):
    ax.set_axisbelow(True);ax.grid(axis='x',color=grid,lw=.65);ax.tick_params(length=0,pad=5);ax.axvline(0,color=ink,lw=.9)
fig,(l,r)=plt.subplots(1,2,figsize=(7.35,3.2),gridspec_kw={'width_ratios':[1.13,1]});fig.subplots_adjust(wspace=.64)
for ax in [l,r]:axes(ax)
for i,(k,title) in enumerate([('gain','Half · mean'),('over1','Half · FA1'),('net_gain','Network'),('hemi_gain','Hemisphere')]):
    for j,t in enumerate(dirs):
        x=main[t][k];lv,up=lims['main'][t][k];l.errorbar(x,3-i+.121*(1-2*j),xerr=[[x-lv],[up-x]],color=cols[j],lw=1.6,marker='os'[j],ms=5,capsize=2.3)
l.set_yticks([3,2,1,0],['Half · mean','Half · FA1','Network','Hemisphere']);l.set_xlim(-.055,.155);l.set_xticks([-.05,0,.05,.10,.15]);l.set_ylim(-.45,3.55);l.set_xlabel('Gain in $R^2$');l.set_title('A   All eligible targets',pad=12)
for i in range(16):
    xx=[a['points'][t]['gain'][i] for t in dirs];r.plot(xx,[15-i,15-i],color='#a6b2ba',lw=.95,zorder=3)
    for j,v in enumerate(xx):r.plot(v,15-i,marker='os'[j],mfc=cols[j],mec='white',mew=.5,ms=5.7,zorder=4)
r.set_yticks([]);r.set_ylabel('One row per participant',labelpad=3);r.set_xticks([0,.05,.1,.15,.2]);r.set_xlim(-.005,.205);r.set_title('B   Matched sample',pad=12);r.set_xlabel('Gain over mean, half masked')
fig.legend(handles=[Line2D([],[],marker='os'[i],linestyle='',color=cols[i],label=names[i]) for i in range(2)],loc='lower center',bbox_to_anchor=(.50,-.22),ncol=2,frameon=False,handletextpad=.12);figout(fig,'gains')
fig,(l,r)=plt.subplots(1,2,figsize=(7.3,2.25),gridspec_kw={'width_ratios':[1.4,1]});fig.subplots_adjust(wspace=.41)
order=['Vis','SomMot','DorsAttn','SalVentAttn','Limbic','Cont','Default'];labs=['VIS','SM','DA','VA','LIM','FP','DM'];net=[n.split('_')[2] for n in b['parcels']];ix=[i for k in order for i,t in enumerate(net) if t==k];assert len(ix)==100
mat=np.array(b['loadings'])[ix].T;mx=np.max(np.abs(mat));cm=LinearSegmentedColormap.from_list('factor',[teal,'#f6f5ed',rust]);im=l.imshow(mat,aspect='auto',cmap=cm,vmin=-mx,vmax=mx,interpolation='nearest');l.set_yticks(range(3),['F1','F2','F3']);l.tick_params(length=0,pad=5);ticks=[];off=0
for k in order:
    n=net.count(k);ticks.append(off+(n-1)/2);off+=n;l.axvline(off-.5,lw=1.1,color='white')
l.set_xticks(ticks,labs,fontsize=7.4);l.set_title('A   Signed loadings by network',pad=10);cb=fig.colorbar(im,ax=l,orientation='horizontal',shrink=.72,pad=.24,aspect=28);cb.ax.tick_params(length=2,labelsize=8)
r.spines['left'].set_visible(True);r.set_title('B   Held-out runs',pad=10);r.set_xlabel('FA rank');r.set_ylabel('Reconstruction $R^2$');r.set_axisbelow(True);r.grid(axis='y',color=grid);r.tick_params(length=0,pad=4)
xx=list(map(int,b['cv']));yy=[t['r2'] for t in b['cv'].values()];r.plot(xx,yy,'o-',ms=4.4,color=ink,lw=1.45);r.plot(3,yy[2],'o',color=rust,ms=6);r.set_xticks([1,3,4,6,8,10]);r.set_ylim(.38,.725);figout(fig,'profiles')
fig,ax=plt.subplots(figsize=(6.85,1.95));ax.set_axisbelow(True);ax.tick_params(length=0,pad=5);ax.grid(axis='x',color=grid,lw=.7);ax.axvline(.5,ls='--',lw=1,color=ink)
for i,k in enumerate(['load','valid','neg']):
    for j,t in enumerate(dirs):
        x=main[t][k];lb,ub=lims['main'][t][k];y=2-i+.132*(1-2*j);ax.errorbar(x,y,xerr=[[x-lb],[ub-x]],color=cols[j],lw=1.5,marker='os'[j],ms=5,capsize=2);ax.text(.746,y,f(x),color=cols[j],va='center',fontsize=8.5)
ax.set_yticks([2,1,0],['Required premises','Validity','Negation']);ax.set_xlim(.24,.8);ax.set_ylim(-.47,2.47);ax.set_xticks([.3,.4,.5,.6,.7]);ax.set_xlabel('Conditional AUC');ax.legend(handles=[Line2D([],[],marker='os'[i],linestyle='',color=cols[i],label=names[i]) for i in range(2)],loc='center left',bbox_to_anchor=(1.01,.5),frameon=False,handletextpad=.12);figout(fig,'conditions')
