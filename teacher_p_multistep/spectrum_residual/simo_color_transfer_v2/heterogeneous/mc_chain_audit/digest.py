"""Select compact human-readable views without making an automated release decision."""
from aggregate import *
def run():
    def tab(n):return pd.read_csv(S/(n+'.csv'))
    out=[]
    def put(name,x):
        out.extend([name,x.to_csv(index=False,float_format='%.7g').strip()])
    a=tab('drift')
    put('drift',pd.DataFrame([dict(changed=a.changed.sum(),n=a.old_outputs.sum(),root=a.max_hz.max(),err=a.forecast_max.max(),checked=a.matches.sum())]))
    a=tab('account')
    put('paired',a[(a.kind=='Added')&a.pair.isin(['Wjoint-Tune','Wjoint-MC','A-Tune'])])
    a=tab('reference')
    put('reference',a[(a.panel!='Q')&(a.kind=='Added')&(a.pair=='Wjoint-Tune')][['panel','sign','reason','events','pp']])
    a=tab('by_site')
    put('site',a[(a.kind=='Added')&(a.pair=='Wjoint-Tune')&(a.panel!='Q')][['panel','site','pp','jpp','ppp']])
    a=tab('means')
    put('orig',a[(a.panel=='Q')&a.arm.isin(['dose','equal'])&a.alpha.isin([.01,1])][['arm','model','alpha','P','J','unmatched','changed','swap','extra','seeds','merged','ambiguous','kept','none','held','jump','rho1']])
    a=tab('interval')
    put('interval',a[a.test.str.match(r'^(dose-iid|common-iid)/[^/]+/[^/]+/(J|unmatched|held|seeds)$|^equal/[^/]+/MC-Wjoint/(extra|unmatched)$|^dose/[^/]+/(MC|Tune)/(changed|swap|certain_share|possible_share|net_unmatched)$')])
    a=tab('switch')
    put('switch',a[['panel','pair','J','unmatched','weak','f1pp','held']])
    a=tab('exposure')
    put('exposure',a[a.model=='Tune'][['panel','kind','changed','count','frequency','gradient','fraction']])
    a=tab('support')
    put('support',a)
    a=tab('breakpoint_counts')
    a=a[(a.model.isin(['MC','Tune']))&(a['style']=='base')&(a.alpha.isin([.01,1.]))&((a.arm=='dose')|((a.arm=='finish')&(a.from_model=='Wjoint')))]
    put('source',a.groupby(['panel','model','alpha','source']).n.sum().unstack(fill_value=0).reset_index())
    put('first',a.groupby(['panel','model','alpha','first']).n.sum().unstack(fill_value=0).reset_index())
    a=tab('flip_counts')
    put('flips',a[a.pair=='Wjoint-Tune'].groupby(['panel','sign','flips']).n.sum().reset_index())
    a=tab('geometry')
    put('region',a[a.alpha.isin([.01,1.])].groupby(['model','alpha','region']).n.sum().unstack(fill_value=0).reset_index())
    (S/'digest.txt').write_text('\n'.join(out)+'\n')
