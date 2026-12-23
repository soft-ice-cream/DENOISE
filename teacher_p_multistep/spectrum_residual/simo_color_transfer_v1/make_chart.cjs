"use strict"
// Produce the effect-size chart using only the already paired development table.
// Run with node make_chart.cjs from the experiment directory.
const fs=require('node:fs')
const chart=(rows)=>{
 const fmt=(x,n=2)=>Number(x).toFixed(n)
 const W=1060,H=562
 const labels={Whiten:'白化后还原',BS:'已有谱校正 BS',P4C:'四步谱扩散 P4C',CE2:'共识 2 步',CE4:'共识 4 步',CE8:'共识 8 步',Wiener:'经验维纳'}
 let svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+W+'" height="'+H+'" viewBox="0 0 '+W+' '+H+'" role="img"><title>5 dB 有色噪声下各方法相对白噪声模型直接使用的增益</title><rect width="100%" height="100%" fill="#f8fafc"/>'
 function txt(x,y,w,size=15,bold=400,align="start",color="#152f44"){svg+='<text x="'+x+'" y="'+y+'" text-anchor="'+align+'" font-size="'+size+'" font-weight="'+bold+'" fill="'+color+'" font-family="system-ui, sans-serif">'+w+'</text>'}
 function line(x,y,v,w,c="#c8d6e1",t=1){svg+='<line x1="'+x+'" x2="'+v+'" y1="'+y+'" y2="'+w+'" stroke="'+c+'" stroke-width="'+t+'" />'}
 txt(24,37,"5 dB 加速度响应  ·  谱校正如何影响模态辨识",23,700)
 txt(24,67,"512 个结构，1024 次多测点观测。对照为同一份有色观测上直接调用 P1。正值代表改善。",15,400,"start","#425c71")
 let items=Object.keys(labels)
 for(let j=0;j<items.length;j++){
  let y=160+j*50
  if(j%2===0)svg+='<rect x="16" y="'+(y-23)+'" width="1028" height="46" fill="#edf3f7" rx="5"/>'
  txt(29,y+6,labels[items[j]],16,items[j]==='BS'||items[j]==='CE4'?700:450)
 }
 for(let [name,h,l,r,i,ticks] of [['shape_f1','频率与振型联合 F1',-16,5,0,[-15,-10,-5,0,5]],['weak','弱模态频率召回率',-25,15,1,[-20,-10,0,10]]]){
  const x0=226+i*426,scale=g=>x0+303*(g-l)/(r-l)
  txt(x0,108,h+'变化（百分点）',17,670)
  for(let z of ticks){let x=scale(z);line(x,134,x,485,z===0?'#53718c':'#c8d6e1',z===0?1.5:1);txt(x,504,''+z,13,450,'middle')}
  items.forEach((m,j)=>{
    let a=rows.find(o=>o.method===m&&o.metric===name&&o.group==='all')
    let y=160+j*50,v=100*a.delta,color=a.lo>0?'#066751':a.hi<0?'#b94a2a':'#576880'
    if(a.lo*100<l||a.hi*100>r)throw Error(JSON.stringify(a))
    let left=scale(100*a.lo),right=scale(100*a.hi)
    line(left,y,right,y,color,2.4);line(left,y-5,left,y+5,color,1.4);line(right,y-5,right,y+5,color,1.4)
    svg+='<circle cx="'+scale(v)+'" cy="'+y+'" r="5.4" fill="'+color+'" stroke="white" stroke-width="1.4"/>'
    txt(x0+375,y+6,(v>0?'+':'')+fmt(v),16,650,'end',color)
  })
 }
 txt(25,541,'点为配对差，线为按结构分层重采样的 95% 区间。联合 F1 要求频率误差不超过 1 Hz 且 MAC ≥ 0.8。',14,450,'start','#455c74')
 return svg+'</svg>\n'
}
const [header,...lines]=fs.readFileSync('artifacts/dev/paired.csv','utf-8').trim().split(/\r?\n/).map(r=>r.split(','))
const values=lines.map(cols=>Object.fromEntries(header.map((name,i)=>[name,cols[i]!==''&&Number.isFinite(Number(cols[i]))?+cols[i]:cols[i]])))
fs.mkdirSync('figures',{recursive:true})
fs.writeFileSync('figures/paired.svg',chart(values))
