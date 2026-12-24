"""Paired held-reference responses from the additive GLS stress test."""
from ema_effects import *
import matplotlib.pyplot as plt
from itertools import product
root=Path(__file__).resolve().parent/'artifacts'
out=root/sys.argv[1]
measures=('joint_f1','f1','extra','frf','same_frf','mac','mpc_est','mpc_ref','df','dz_signed_pp','dzpp','dz_rel')
def average(lines):
    d={}
    for k in measures:
        v=[float(q[k]) for q in lines if q[k] not in ('',None)]
        d[k]=np.mean(v) if v else None
    return d

def run():
    scores=defaultdict(dict);links=defaultdict(dict);audit=[];sources={};nfe=0;indep=[]
    fields=('case','layout','drive','holdout','db','spectrum')
    key=lambda r:tuple(r[f] for f in fields)
    for i in range(6):
        p=root/f'O{i:02d}'
        ctrl=verify(p)
        assert ctrl['updates']==0 and ctrl['seed']==275081
        for k,h in ctrl['source'].items():assert sha(root.parents[4]/k)==h
        nfe+=ctrl['nfe']
        sources[ctrl['case']]=sha(p/'OK.json')
        archive=root/f'L{i:02d}';verify(archive)
        lab=lambda r:(r['impact'],r['spectrum'],int(r['db']))
        old={lab(r):r for r in rows(archive/'exposure.csv')}
        fresh=rows(p/'exposure.csv');assert len(fresh)==96
        for r in fresh:
            ref=old[lab(r)]
            assert ref['K']==r['K'] and ref['innovation']!=r['innovation'] and ref['Y']!=r['Y']
            indep.append(r['Y'])
        audit+=rows(p/'algebra.csv')
        for r in rows(p/'scores.csv'):
            z=key(r)
            assert r['arm'] not in scores[z]
            scores[z][r['arm']]=r
        for r in rows(p/'links.csv'):
            z=key(r)
            assert int(r['target']) not in links[z,r['arm']]
            links[z,r['arm']][int(r['target'])]=float(r['mac'])>=.8
    assert len(scores)==720 and len(set(indep))==576 and len(sources)==6
    versions=['post','pre','gls']
    arms=[a+'_'+m for a in versions for m in ('raw','MU','M','Wjoint')]
    contrasts=[('gls_M','post_M'),('pre_M','post_M'),('gls_M','pre_M'),('gls_raw','post_raw'),
             ('gls_MU','post_MU'),('gls_Wjoint','post_Wjoint'),('pre_Wjoint','post_Wjoint')]
    for m in versions:
        contrasts.extend([(m+'_M',m+'_'+ref) for ref in ('raw','MU','Wjoint')])
    parts0=defaultdict(list)
    for z,block in scores.items():
        assert sorted(block)==sorted(arms)
        assert all(block['pre_raw'][k]==block['post_raw'][k] for k in measures)
        counts=lambda m:[int(block[m][k]) for k in ('refs','reported','matches','joint')]
        for a,b in contrasts:
            p=parts(counts(a),counts(b),links[z,a],links[z,b])
            assert abs(p['total_pp']-100*(float(block[a]['joint_f1'])-float(block[b]['joint_f1'])))<1.e-10
            parts0[z,a,b]=p
    raw=[];macro=[];changes=[]
    for layout,sp,db in product(('SIMO','multi_ref'),('W','Mx','R','X','color'),('0','5','both')):
        chosen=[key for key in scores if key[1]==layout and (db=='both' or db==key[4]) and
                (key[5]==sp or sp=='color' and key[5]!='W')]
        top=dict(layout=layout,spectrum=sp,db=db)
        by=defaultdict(dict)
        for case in sources:
            vals=[z for z in chosen if z[0]==case]
            assert len(vals)==3*(4 if layout=='SIMO' else 1)*(2 if db=='both' else 1)*(3 if sp=='color' else 1)
            for arm in arms:
                r=average([scores[z][arm] for z in vals])
                by[arm][case]=r
                raw.append(dict(top,arm=arm,case=case,**r))
        for arm in arms:
            macro.append(dict(top,arm=arm,**average(by[arm].values())))
        for a,b in contrasts:
            d=[{k:by[a][c][k]-by[b][c][k] for k in measures} for c in sources]
            v=[q['joint_f1'] for q in d]
            p=[parts0[z,a,b] for z in chosen]
            e={k:np.mean([q[k] for q in p]) for k in ('only_pair_pp','mac_flip_pp','reports_pp','total_pp')}
            assert abs(e['total_pp']-100*np.mean(v))<1e-10
            changes.append(dict(top,first=a,second=b,**average(d),cases_up=sum(t>1.e-10 for t in v),
                      lo_case=min(v),hi_case=max(v),**e))
    tab(out/'cases.csv',raw);tab(out/'contrasts.csv',changes);tab(out/'means.csv',macro)
    checks={k:max(float(r[k]) for r in audit) for k in ('closure','identity','normal')}
    checks['min_psd']=min(float(r['min_psd']) for r in audit)
    cond=[]
    for sp in ('W','Mx','X','R'):
        rr=[r for r in audit if r['spectrum']==sp]
        cond.append(dict(spectrum=sp,residual_noise=np.mean([float(r['theory_ratio']) for r in rr]),
                         shift=np.mean([float(r['shift']) for r in rr])))
    tab(out/'covariance.csv',cond)
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.8),layout='constrained')
    order=['raw','MU','M','Wjoint'];x=np.arange(len(order))
    for ax,layout in zip(axes,('SIMO','multi_ref')):
        keep={r['arm']:r for r in macro if r['layout']==layout and r['spectrum']=='color' and r['db']=='both'}
        for k,(version,word,col) in enumerate(zip(versions,('Per hit, then H1','H1 first','GLS first'),('#5773a2','#daa04e','#258879'))):
            y=[100*keep[version+'_'+m]['joint_f1'] for m in order]
            bars=ax.bar(x+.26*(k-1),y,.25,color=col,label=word)
            ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2,rotation=90)
        ax.set_xticks(x,order)
        ax.set_ylim(0,100*max(r['joint_f1'] for r in keep.values())*1.27)
        ax.set_ylabel('Joint F1 against held hit (%)')
        ax.spines[['top','right']].set_visible(False)
        ax.set_title('Each location separately' if layout=='SIMO' else 'Four references jointly')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='outside lower center',frameon=False)
    fig.suptitle('IPPT truss   /   Two impacts   /   Fresh added color at 0 and 5 dB',weight='bold')
    fig.savefig(out/'two_hits.png',dpi=140)
    write_ok(out,nfe=0,upstream_nfe=nfe,updates=0,source=sha(Path(__file__)),parts=sha(Path(__file__).parent/'ema_effects.py'),
             hashes=sources,checks=checks,fresh=len(indep),rows=sum(len(v) for v in scores.values()))
if __name__=='__main__':run()
