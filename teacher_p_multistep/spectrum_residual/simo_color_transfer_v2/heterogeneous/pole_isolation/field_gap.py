"""Explain field gaps at identical observation, source for readout, and holdout."""
from evidence_checks import *

def fields():
    panels=[];sites=[];macblocks=[];dups=[]
    old=tab(arc/'crsummary/panel.csv')
    gap=tab(arc/'crsummary/catalog_gaps.csv')
    for pn in ['T','F']:
        s=read_tables(arc/'crscores'/pn,'scores')
        m=read_tables(arc/'crscores'/pn,'modes')
        idx=['group','holdout']
        for (b,d),ss in s.groupby(['batch','db']):
            for sp in ['ALL','Mx','X','R']:
                sub=ss if sp=='ALL' else ss[ss.spectrum.eq(sp)]
                lab=dict(panel=pn,batch=b,db=d,spectrum=sp)
                q=m[m.group.isin(sub.group.unique())]
                x,y=[sub[sub.method.eq(k)].set_index(idx).sort_index() for k in ['CC_W','Wjoint']]
                assert x.index.equals(y.index) and (x.R==y.R).all()
                close('same_fit_input',x.direct_frf,y.direct_frf)
                close('same_fixed',x.fixed_abs,y.fixed_abs)
                tab0=x[['uid','site','R']].copy()
                for k in ['P','J','f1','paired','forecast','free_abs','freq_f1','dz']:
                    tab0['cc_'+k]=x[k]
                    tab0['wj_'+k]=y[k]
                tab0['delta']=x.f1-y.f1
                c=1./(x.R+x.P);w=1./(y.R+y.P)
                tab0['count_effect']=(x.J+y.J)*(c-w)
                tab0['match_effect']=(x.paired-y.paired)*(c+w)
                tab0['mac_effect']=((y.paired-y.J)-(x.paired-x.J))*(c+w)
                effects=['count_effect','match_effect','mac_effect']
                close('F1_symmetric',tab0.delta,tab0[effects].sum(axis=1),2e-11)
                a,z=[q[q.method.eq(method)].set_index(idx+['mode']).sort_index() for method in ['CC_W','Wjoint']]
                assert a.index.equals(z.index)
                common=(a.matched==1)&(z.matched==1)
                for side,win,lose,other in [('cc',a,z,'CC_W'),('wj',z,a,'Wjoint')]:
                    block=win[(win.joint==1)&(lose.joint==0)]
                    offline=gap[(gap.panel==pn)&(gap.db==d)&(gap.batch==b)&(gap.spectrum==sp)&(gap.recovered==other)&(
                        gap['missing']==('Wjoint' if side=='cc' else 'CC_W'))]
                    assert len(offline)==1
                    orig=offline.iloc[0]
                    assert len(block)==orig.n
                    for cause in ['mac','assignment','merged','median_out','short','no_roots']:
                        ct=int(lose.loc[block.index].selection.eq(cause).sum())
                        assert ct==orig[cause],(side,cause,ct,orig[cause])
                    for status,test in [('all',common),('only',common&win.joint.eq(1)&lose.joint.eq(0))]:
                        sel=win[test];oth=lose[test]
                        macblocks.append(dict(lab,case=status,winner=other,n=len(sel),
                            mac=sel.free_mac.mean(),other_mac=oth.free_mac.mean(),
                            dz=abs(sel.damping-sel.zeta).mean(),other_dz=abs(oth.damping-oth.zeta).mean(),
                            df=abs(sel.assigned-sel.fd).mean(),other_df=abs(oth.assigned-oth.fd).mean(),
                            ratio=(sel.damping/sel.zeta).median(),other_ratio=(oth.damping/oth.zeta).median(),
                            better_z=int((abs(sel.damping-sel.zeta)<abs(oth.damping-oth.zeta)).sum())))
                    tab0[side+'_only']=(win.joint.eq(1)&lose.joint.eq(0)).groupby(level=idx).sum()
                close('net items',tab0.cc_only-tab0.wj_only,x.J-y.J)
                ag=tab0.groupby(['uid','site']).mean()
                for (u,site),row in ag.iterrows():
                    sites.append(dict(lab,uid=u,site=site,**row.to_dict()))
                res=ag.mean().to_dict()
                for k in ['P','J','R','paired','cc_only','wj_only']:
                    for side in ([''] if k in ['R','cc_only','wj_only'] else ['cc_','wj_']):
                        res[side+k+'_sum']=int(tab0[side+k].sum())
                for side,method in [('cc','CC_W'),('wj','Wjoint')]:
                    item=old[(old.panel==pn)&(old.db==d)&(old.batch==b)&(old.spectrum==sp)&(old.method==method)]
                    close('old_F1',res[side+'_f1'],item.f1.to_numpy())
                panels.append(dict(lab,settings=len(ag),**res))
                if sp!='ALL':
                    dups.append(tab0.reset_index().assign(**lab))
    put('field_rollup',panels);put('field_sites',sites);put('field_mac',macblocks)
    put('field_folds',pd.concat(dups,ignore_index=True))
