"""Read-only EUCLID_14000 EMA inference on fused observations."""
from __future__ import annotations
import numpy as np
import torch
import bench_common as C

def load():
 C.O.backend()
 z=C.source();net=C.O.model().cuda().eval().requires_grad_(False)
 net.load_state_dict(z['ema']['EUCLID'],strict=True)
 assert C.O.B.parameter_hash(net)==C.O.B.B.L.R.parameter_hash(z['ema']['EUCLID'])
 return net
def denoise(net,z):
 z=np.asarray(z,np.float32);assert z.shape[-1]==C.N
 f,q,d,_=C.O.B.inference(net,z.reshape(-1,C.N),C.TAU,batch=16,components=False)
 assert np.isfinite(d).all()
 return d.reshape(z.shape).astype(np.float32)
