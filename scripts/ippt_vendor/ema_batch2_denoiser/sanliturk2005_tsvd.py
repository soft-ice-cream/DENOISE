from .base import *
class SC(PerChannel):
    def run(self,a,fs,rank=None,n_cols=None):
        n=min(n_cols or (200 if len(a)>=500 else len(a)//2),len(a)//2)
        # Transpose the tall Hankel matrix to use its smaller Gram matrix.
        A,U,s=rect(a,n)
        r=rank or rank_gap(s)[0]
        return reconstruct(A,U,r),dict(rank=r,sv_ratio=s[:r].sum()/max(s[r:].sum(),1.e-25))
denoise=SC().denoise
