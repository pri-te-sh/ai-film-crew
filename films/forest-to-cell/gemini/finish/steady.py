"""Motion-compensated temporal clean-up: each frame is averaged with its neighbours after following the motion
(dense optical flow), only where they agree. usage: steady.py GLOB OUTDIR FIRST LAST [R] """
import sys,cv2,numpy as np,os
from concurrent.futures import ProcessPoolExecutor
def flow(a,b):
    d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); d.setFinestScale(1)
    g=lambda x:cv2.GaussianBlur(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY),(0,0),1.6)
    cl=cv2.createCLAHE(3.0,(8,8)); return d.calc(cl.apply(g(a)),cl.apply(g(b)),None)
def warp(b,f):
    h,w=f.shape[:2]; y,x=np.mgrid[0:h,0:w].astype(np.float32)
    return cv2.remap(b,x+f[...,0],y+f[...,1],cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REFLECT_101), ((x+f[...,0]>=0)&(x+f[...,0]<w)&(y+f[...,1]>=0)&(y+f[...,1]<h))
def one(a):
    pat,out,n,F,L,R=a
    o=f'{out}/{os.path.basename(pat%n)}'
    c=cv2.imread(pat%n); acc=c.astype(np.float32); W=np.ones(c.shape[:2],np.float32)
    for k in range(-R,R+1):
        m=n+k
        if k==0 or m<F or m>L or not os.path.exists(pat%m): continue
        b=cv2.imread(pat%m); f=flow(c,b); bw,ok=warp(b,f)
        # agreement judged on a small blurred patch: real motion errors reject, single-pixel noise does not
        e=np.abs(cv2.GaussianBlur(bw,(0,0),2.0).astype(np.float32)-cv2.GaussianBlur(c,(0,0),2.0)).max(2)
        w=np.exp(-(e/5.0)**2)*ok*(0.9 if abs(k)==1 else 0.7)
        acc+=bw.astype(np.float32)*w[...,None]; W+=w
    cv2.imwrite(o,np.clip(acc/W[...,None]+.5,0,255).astype(np.uint8)); return n
if __name__=='__main__':
    pat,out,F,L=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); R=int(sys.argv[5]) if len(sys.argv)>5 else 2
    os.makedirs(out,exist_ok=True); cv2.setNumThreads(2)
    with ProcessPoolExecutor(5) as ex: list(ex.map(one,[(pat,out,n,F,L,R) for n in range(F,L+1)]))
    # boil = residual after following motion, sharp detail only
    def boil(p,n):
        a,b=cv2.imread(p%n),cv2.imread(p%(n+1)); w,ok=warp(b,flow(a,b)); d=(a.astype(np.float32)-w).mean(2)
        return float(np.sqrt((d[ok]**2).mean())), float(cv2.Laplacian(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),cv2.CV_32F).std())
    mid=[(F+L)//2-3,(F+L)//2,(F+L)//2+3]
    for nm,p in (('before',pat),('after',f'{out}/{os.path.basename(pat)}')): print(nm,'boil rms / sharpness',np.mean([boil(p,n) for n in mid],0).round(3))
