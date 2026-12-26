"""Group includes all methods at the same frequency grid. Scores from one hammer set stay together."""
from mg_io import *
PARTS=["T0","T1","F0","F1","F2","F3","Q00","Q01","Q02","Q03","Q04","Q05","Q06","Q07","Q08","Q09","Q10","Q11"]
SIZES={'Q':96,'T':6,'F':16}
KEYS=['panel','kind','db','spectrum','cal','gate','method']
UNIT=['uid','cluster','site']
COLOR=['Mx','X','R']
METRICS=['R','P','J','paired','rejected','unmatched','weak','weak_joint','weak_mac_n','near_both',
    'f1','freq_f1','soft','recall','precision','false','forecast','direct','wave_nmse','frf','modal_frf','held',
    'df','dz','df_rel','dz_rel','mac_avg','base_energy','err_energy','noise_energy','matched_energy','band_nmse','noise_nmse']
def load(parts,name):
    frames=[csv(p) for part in parts for p in sorted((OUT/part).glob(name+'_*.csv.gz'))]
    return pd.concat(frames,ignore_index=True)
def ledger(parts,dest):
    checkprev()
    hashes={};rows=[]
    for n in parts:
        v=verify_stage(n)
        assert v['updates']==0 and v['controls']==sha(OUT/'mgcontrol/OK.json')
        hashes[n]=sha(OUT/n/'OK.json')
        l=read(OUT/n/'ledger.json')
        assert len(l)==v['n'] and v['scores']==sum(t['rows']['scores'] for t in l)
        for t in l:
            p=t['replication']
            r={k:a for k,a in t.items() if k not in ['rows','replication','samejob']}
            r.update(t['rows'])
            if t.get('samejob'):
                z=t['samejob']
                r.update(overlap=z['same_source'],paired_checks=z['checked'],paired_changed=z['changes'],
                    **{'pair_gap_'+k:v for k,v in z['maxgap'].items()},**{'pair_diff_'+k:v for k,v in z['mismatch'].items()})
            if p:
                assert p['hashes']['Y']==p['hashes']['K_used']==0
                r.update(replayed=p['matched'],gt1e7=p['above'],changed=p['count_changed'],
                         **{'gap_'+k:v for k,v in p['maxima'].items()},**{'diff_'+k:v for k,v in p['hashes'].items()})
            rows.append(r)
    led=write(dest,'ledger',rows,False)
    assert led.groupby('panel').size().to_dict()==SIZES and not led.duplicated(['panel','uid']).any()
    return hashes,led
def pct(df):
    df=df.copy()
    df['weak_recall']=df.weak_joint/df.weak.replace(0,np.nan)
    df['weak_coverage']=df.weak_mac_n/df.weak.replace(0,np.nan)
    df['ratio']=df.err_energy/df.noise_energy.replace(0,np.nan)
    df['over_pair']=df.err_energy/df.matched_energy.replace(0,np.nan)
    df['rel_shift']=np.sqrt(df.err_energy/df.base_energy)
    return df
def grouped(d,keys,cols=METRICS):
    return d.groupby(keys,dropna=False,as_index=False)[cols].mean()
def collapse(dest,parts,led):
    raw=load(parts,'scores')
    assert len(raw)==led.scores.sum()
    assert not raw.duplicated(KEYS+['batch','uid','holdout']).any()
    assert np.max(abs(raw.f1-2*raw.J/(raw.P+raw.R)))<1e-9
    assert np.max(abs(raw.J+raw.rejected-raw.paired))==0
    assert np.max(abs(raw.unmatched+raw.paired-raw.P))==0
    assert (raw.loc[raw.kind=='Probe','noise_energy']==0).all()
    assert raw.groupby(KEYS+['uid','batch']).size().eq(np.where(raw.groupby(KEYS+['uid','batch']).size().index.get_level_values(0)=='Q',1,3)).all()
    # Explicit rows for the predeclared per-seed tests.
    sub=raw[(raw.db.isin([0,5]))&(raw.kind=='Added')&(raw.gate==3)&raw.spectrum.isin(COLOR)]
    partsum=grouped(sub,[k for k in KEYS if k!='spectrum']+['batch'])
    write(dest,'seeds',pct(partsum),False)
    raw['method']=raw.method.str.replace('[01]$','',regex=True)
    a=grouped(raw,KEYS+UNIT)
    c=a[a.spectrum.isin(COLOR)].copy();c['spectrum']='Color'
    assert c.groupby(KEYS+UNIT).size().eq(3).all()
    c=grouped(c,KEYS+UNIT)
    q=pd.concat([a,c],ignore_index=True)
    assert (q.groupby(KEYS).size().to_numpy()==q.groupby(KEYS).size().index.get_level_values(0).map(SIZES).to_numpy()).all()
    report=pct(grouped(q,KEYS))
    write(dest,'parents',pct(q))
    write(dest,'headline',report[report.spectrum.isin(['Color','Real'])],False)
    write(dest,'spectra',report[~report.spectrum.isin(['Color','Real'])],False)
    write(dest,'field_detail',pct(q[(q.panel!='Q')&(q.spectrum.isin(['Color','W','Real']))]))
    return q,report,partsum
def compare_old(report,dest):
    a=csv(OLD/'qestats/headline.csv')
    b=report.merge(a,on=KEYS,suffixes=('','_old'),validate='one_to_one')
    gaps={}
    for k in ['P','R','J','f1','weak_recall','forecast','modal_frf','frf','wave_nmse']:
        b[k+'_gap']=b[k]-b[k+'_old']
        gaps[k]=b[k+'_gap'].abs().max()
    out=write(dest,'review',b[KEYS+[k+'_gap' for k in gaps]],False)
    return dict(cells=len(out),maxabs=gaps)
