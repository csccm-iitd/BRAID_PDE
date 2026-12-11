"""One finer RB 2D reference (128 x 64) started from the 64 x 32 one, to score refined fields against a
solution they were not computed at.  python references/fine_rb2d.py RA n1b|n2|n3   (from the repo root)"""
import sys, numpy as np, os
sys.path.insert(0,'.')
from braid.physics.rayleigh_benard import run_dedalus_newton, spectral
Ra,f=float(sys.argv[1]),sys.argv[2]; L=4.0
d=dict(np.load(f'references/rb2d/Ra{Ra:g}/rb2d_Ra{Ra:g}_L4_{f}.npz'))
N,Nz=128,64
xs=np.arange(N)*L/N; zc=(np.arange(Nz)+.5)/Nz; X,Z=np.meshgrid(xs,zc,indexing='ij'); p=np.stack([X.ravel(),Z.ravel()],-1)
g={'x':xs,'z':zc}
for k in ('u','w','T'): g[k]=spectral.evaluate(d[k],d,p).reshape(N,Nz)
out=run_dedalus_newton(g,Ra,L,N,Nz)
os.makedirs('references/rb2d_fine',exist_ok=True)
np.savez(f'references/rb2d_fine/rb2d_Ra{Ra:g}_L4_{f}.npz',**out)
print(Ra,f,'converged',out['converged'],'Nu',float(out['Nu']),'vs',float(d['Nu']),flush=True)
