"""No absolute-error or logarithmic term in the B/C objectives."""
import torch
from model import spectrum, scale


def mmse_topk(pred, target, estimate, truth):
    unit = scale(estimate)
    err = (pred-target)/unit
    wave_l2 = err.square().mean()
    pair = torch.cat([pred/unit,target/unit])
    terms = []
    for n in (128,512,2048):
        windows = pair.unfold(-1,n,n//4)
        if n != 2048:
            windows = windows*torch.hann_window(n,device=pred.device)
        a,b = spectrum(windows).chunk(2)
        terms.append((a-b).abs().square().mean())
    mask = spectrum(target).abs().square() < .05*truth
    norm_amp = torch.sqrt(spectrum(pred).abs().square()/(truth+1e-8)+1e-8)
    peak = (norm_amp*mask).topk(16,dim=-1).values.mean()
    return wave_l2, torch.stack(terms).mean(), peak
