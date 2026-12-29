"""B2-v2 loss with full-window peak weighting."""
import torch
from model import spectrum,scale

def components(pred,target,estimate,truth):
    unit=scale(estimate)
    err=(pred-target)/unit
    wave_l2=err.square().mean()
    pair=torch.cat([pred/unit,target/unit])
    terms=[]
    for length in (128,512,2048):
        windows=pair.unfold(-1,length,length//4)
        if length!=2048: windows=windows*torch.hann_window(length,device=pred.device)
        a,b=spectrum(windows).chunk(2)
        diff=(a-b).abs().square()
        if length==2048:
            peak_mask=spectrum(target).abs().square() >= .2*truth
            # full-window has one frame and exact frequency alignment
            diff=diff*torch.where(peak_mask[:,None,:],torch.full_like(peak_mask[:,None,:],2.,dtype=diff.dtype),
                           torch.ones_like(peak_mask[:,None,:],dtype=diff.dtype))
        terms.append(diff.mean())
    stft_l2=torch.stack(terms).mean()
    mask=spectrum(target).abs().square()<.05*truth
    norm_amp=torch.sqrt(spectrum(pred).abs().square()/(truth+1e-8)+1e-8)
    peak=(norm_amp*mask).topk(16,dim=-1).values.mean()
    return dict(L_wave=wave_l2,L_stft=stft_l2,L_peak_topk=peak)

def mmse_topk(pred,target,estimate,truth):
    v=components(pred,target,estimate,truth)
    return v['L_wave'],v['L_stft'],v['L_peak_topk']
