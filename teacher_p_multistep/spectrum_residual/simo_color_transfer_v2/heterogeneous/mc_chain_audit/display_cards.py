"""Portable, self-contained case sheets with a shared scale per event. No raw signals."""
from aggregate import *
from html import escape
def render():
    rows=pd.read_csv(S/'cards.csv')
    header="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>桁架 · 未配频案例</title>
<style>body{background:#f1f3f4;font:16px/1.6 system-ui;margin:auto;max-width:980px;color:#173142}
article,header{background:white;padding:2em;margin:12px;border-radius:8px;break-inside:avoid}svg{width:100%}
span{margin-right:16px;font-weight:600}small{color:#536675}h2{margin:0}</style>
<header><h1>桁架未配频案例</h1>曲线为 H1 最大奇异值。每张卡以七条曲线的局部最大值为 0 dB，横轴为频率，虚线标出 Tune 候选。原生三锤含留出锤，仅作事后描述。删根差按全带留锤响应能量归一。各卡按层抽取，不能据此估计全体比例。</header>"""
    colors=['#687881','#186ac4','#ca5630','#9359ac','#00795b','#443926','#bf9111']
    freq=np.arange(160.,1201.,4)
    html=[header]
    for r in rows.itertuples():
        tag=f'{r.case}_{r.holdout}_sv_'
        methods=['raw','Wjoint','MC','A'+r.method[-1],r.method,'two','three']
        sel=abs(freq-r.hz)<=60.
        x=freq[sel]
        with np.load(OUT/r.part/str(r.uid)/'roots.npz') as disk:
            y=np.stack([disk[tag+m][sel] for m in methods])
        db=20*np.log10(np.maximum(y/y.max(),1e-8))
        top=5*np.ceil(max(10,-db.min())/5)
        px=lambda f:55+(f-x[0])/(x[-1]-x[0])*810
        py=lambda a:18-210*a/top
        title=escape(str(r.site))+' · '+['低','中','高'][int(r.band)]+'频 · '+('高' if r.high else '低')+'响应 · '+('层内最大' if r.selection=='max' else '层内中位附近')
        html.append(f'<article><h2>{title}　{r.hz:.2f} Hz</h2><small>case {r.case}　留锤 {r.holdout}　{r.method} 根 {r.j}　链长 {r.length}　其他两折复现 {r.recur}/2</small><p>删根差　全带 {r.delta:.5g}　局部 {r.local:.5g}</p>')
        for color,name in zip(colors,methods):
            label={'two':'原生两锤','three':'原生三锤'}.get(name,name)
            html.append(f'<span style="color:{color}">{label}</span>')
        html.append('<svg viewBox="0 0 900 275" font-size="14">')
        for level in np.linspace(0,-top,5):
            html.append(f'<path stroke="#d9e2e5" d="M55 {py(level)} h810"/><text x="5" y="{py(level)+4}">{level:g}</text>')
        for f in np.linspace(x[0],x[-1],6):
            html.append(f'<text text-anchor="middle" x="{px(f)}" y="254">{f:g}</text>')
        html.append(f'<path stroke="#26374d" stroke-dasharray="4" d="M{px(r.hz)} 18 v210"/>')
        for y,color in zip(db,colors):
            points=' '.join(f'{px(f):.1f},{py(a):.1f}' for f,a in zip(x,y))
            html.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{points}"/>')
        html.append('</svg></article>')
    (S/'cards.html').write_text('\n'.join(html)+'</html>',encoding='utf8')
