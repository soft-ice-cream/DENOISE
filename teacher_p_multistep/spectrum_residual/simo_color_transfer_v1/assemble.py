"""Verify the paired optimization, keep every selected checkpoint and recomputation keys."""
from crio import *
from views import save_source,history,check_ids
from calibrator import *
import shutil
def load_head(k,step=1024):
    a=out/k;info=verify(a)
    assert info['source']==save_source('calibrator.py','fit_residual.py') and info['updates']==1024
    assert info['teacher']==TEACHER and info['teacher_updates']==0
    f=a/f'weights_{step:04d}.pt'
    cm=next(i for i in info['checkpoints'] if i['step']==step)
    assert sha(f)==cm['sha']
    state=torch.load(f,map_location='cpu',weights_only=True)
    assert state['arm']==k and state['step']==step
    model=Calibrator(k).eval()
    model.load_state_dict(state['model'])
    assert train.weight_hash(model)==cm['weight_digest']
    return model,info
def verify_data():
    d=out/'training'
    data=[];inputs={};saved={};traces=[];nfe=0
    for tag in [f'T{i:02d}' for i in range(8)]:
        a=out/tag;info=verify(a)
        assert info['source']==save_source() and info['teacher']==TEACHER
        data+=read(a/'parents.json')
        traces+=rows(a/'views.csv')
        nfe+=info['nfe']
        inputs[tag]=sha(a/'OK.json')
        shutil.copyfile(a/'OK.json',d/(tag+'_manifest.json'))
    check_ids(data,history())
    assert len(data)==1024 and nfe==11264 and len(traces)==4096
    save(d/'parents.json',data)
    tab(d/'views.csv',traces)
    control=None;initial=set();note=[];summary=[]
    for k in ARMS:
        trainlog=rows(out/k/'training.csv')
        assert len(trainlog)==1024
        stamp=[(v['indices'],v['batch'],v['lr']) for v in trainlog]
        if control is None:control=stamp
        assert stamp==control
        for step in [512,1024]:
            m,rec=load_head(k,step)
            assert rec['arm']==k and rec['shards']==inputs
            if k!='R':initial.add(rec['init'])
            c=rec['checkpoints'][step//512-1]
            note.append(dict(arm=k,split=rec['train_split'],data_seed=273111,init_seed=rec['seed'],
                 order_seed=rec['order_seed'],step=step,parent_views=step*16,parameters=rec['parameters'],
                 file=str((out/k/c['file']).relative_to(root)),sha256=c['sha'],model=c['weight_digest']))
        saved[k]=sha(out/k/'OK.json')
        mean=lambda field:float(np.mean([float(q[field]) for q in trainlog[-128:]]))
        summary.append(dict(arm=k,base=mean('base'),loss=mean('loss'),normalized_mse=mean('nm'),
            grad_norm=mean('grad'),clip_fraction=np.mean([float(q['grad'])>1 for q in trainlog])))
    assert len(initial)==1 and len(note)==10
    tab(d/'checkpoints.csv',note);tab(d/'training_summary.csv',summary)
    print(summary,flush=True)
    write_ok(d,teacher=TEACHER,nfe=nfe,fit=saved,shards=inputs,total_updates=5120,white_updates=0,checked_batches=1024,
             same_initial=list(initial),code=sha(root/'assemble.py'),spec=sha(root/'FIT.md'))
if __name__=='__main__':verify_data()
