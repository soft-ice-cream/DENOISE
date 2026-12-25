"""Additional accounting on existing rows only: exact F1 and weak-amplitude contrasts.
No pole readout, model selection, model evaluations or new thresholds.
"""
from statistics_wh import *

def f1_partition(scores,out):
    group=['dataset','domain','tail','uid','batch','holdout','db','spectrum','case']
    # Retain all five boundary arms, the original specimens and both known panels.
    a=scores[scores.domain!='band80'].set_index(group+['method'])
    assert a.index.is_unique
    parts=[]
    for ctrl,k in [('MC','MI'),('C','I'),('MI','MU'),('MU','M'),('M','M_W'),('M','G100'),('Wjoint','M_W')]:
        if not {ctrl,k}<=set(scores.method):raise AssertionError(k)
        z=a.xs(k,level='method')
        x=a.xs(ctrl,level='method').loc[z.index]
        assert np.array_equal(x.R,z.R)
        d0=x.R+x.P;d1=z.R+z.P
        w=(x.J+z.J)/(d0*d1)
        t=pd.DataFrame(index=z.index)
        t['first']=k;t['base']=ctrl
        t['dF']=z.f1-x.f1;t['dJ']=z.J-x.J;t['dP']=z.P-x.P
        t['dUnmatched']=z.unmatched-x.unmatched;t['dRejected']=z.rejected-x.rejected
        t['numerator']=t.dJ*(1/d0+1/d1);t['size']=-t.dP*w
        t['hit']=t.numerator-t.dJ*w
        t['miss_frequency']=-t.dUnmatched*w
        t['miss_mac']=-t.dRejected*w
        t['closure0']=abs(t.dF-t.numerator-t['size'])
        t['closure1']=abs(t.dF-t.hit-t.miss_frequency-t.miss_mac)
        assert (t.dP==t.dJ+t.dUnmatched+t.dRejected).all()
        assert t[['closure0','closure1']].max().max()<1e-8
        parts.append(t.reset_index())
    a=pd.concat(parts,ignore_index=True)
    a.to_csv(out/'f1_by_record.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.12g')
    g=rootkeys+['first','base']
    vals=['dF','dJ','dP','dUnmatched','dRejected','numerator','size','hit','miss_frequency','miss_mac']
    b=expand(a).groupby(g+['uid','case'])[vals].mean().reset_index()
    csvout(out,'f1_by_setting',b[b.dataset.isin(['frame','truss'])])
    f=b.groupby(g)[vals].mean()
    f['units']=b.groupby(g).size()
    csvout(out,'f1_parts',f.reset_index())
    print('F1 closure',len(a),a.closure0.max(),a.closure1.max())
    print(f.loc[('truss','native',-1,-1,'W','MI','MC')].to_dict())

def paired_weak(modes,out):
    a=modes[modes.dataset.isin(['replay','new'])].copy()
    g=['dataset','uid','mode','db','spectrum']
    b=a.set_index(g+['method']);assert b.index.is_unique
    m=b.xs('M',level='method')
    diffs=[]
    for name in ['M_W','M_raw']:
        v=b.xs(name,level='method').loc[m.index]
        assert (m.matched==v.matched).all()
        d=pd.DataFrame(index=m.index)
        d['method']=name
        d['matched']=v.matched
        d['gain']=((v.joint==1)&(m.joint==0)).astype(int)
        d['loss']=((v.joint==0)&(m.joint==1)).astype(int)
        d['fixed_abs_change']=v.fixed_abs-m.fixed_abs
        d['free_abs_change']=v.free_abs-m.free_abs
        d['free_mac_change']=v.free_mac-m.free_mac
        d['matched_fixed']=d.fixed_abs_change.where(v.matched==1)
        d['penalty_interaction']=d.free_abs_change-d.matched_fixed
        d['fixed_improved']=(d.fixed_abs_change < -1e-9).astype(int)
        d['free_improved']=(d.free_abs_change < -1e-9).astype(int)
        d['switch']=((d.matched_fixed< -1e-9)&(d.free_abs_change>1e-9)).astype(int)
        diffs.append(d.reset_index())
    d=pd.concat(diffs,ignore_index=True)
    d.to_csv(out/'weak_pairs.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.12g')
    key=['dataset','db','spectrum','method']
    f=expand(d).groupby(key)
    summary=f[['gain','loss','fixed_improved','free_improved','matched','switch']].sum().join(
        f[['fixed_abs_change','free_abs_change','free_mac_change','matched_fixed','penalty_interaction']].mean())
    summary['n']=f.size()
    csvout(out,'weak_partition',summary.reset_index())
    print(summary.reset_index().query("db==-1 and spectrum=='color'").to_string(index=False))

if __name__=='__main__':
    out=D/sys.argv[1]
    f1_partition(pull('scores'),out)
    paired_weak(pull('modes'),out)
