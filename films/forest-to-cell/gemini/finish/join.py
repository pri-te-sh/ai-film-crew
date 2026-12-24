"""Join the final frames: forest 1-829, leaf 800-909, cell 898-1104 -> 1080p24 H.264.
usage: join.py OUT.mp4 [START END] [--fade A B] [--check]"""
import sys, subprocess, os, numpy as np
from PIL import Image
a=[x for x in sys.argv[1:] if x!='--check']; check='--check' in sys.argv
FA,FB=800,816
if '--fade' in a: i=a.index('--fade'); FA,FB=int(a[i+1]),int(a[i+2]); del a[i:i+3]
out=a[0]; S,E=(int(a[1]),int(a[2])) if len(a)>2 else (1,1104)
F=lambda n:f'renders/final/forest/frame_{n:04d}.png'
L=lambda n:f'renders/final/micro/leaf_{n:04d}.png'
C=lambda n:f'renders/final/micro/cell_{n:04d}.png'
def w(n,a,b): t=min(1,max(0,(n-a)/(b-a))); return t*t*(3-2*t)
def plan(n):
    if n<=FA: return [(F(n),1)]
    if n<FB: k=w(n,FA,FB); return [(F(n),1-k),(L(n),k)]
    if n<=898: return [(L(n),1)]
    if n<909: k=w(n,898,909); return [(L(n),1-k),(C(n),k)]
    return [(C(n),1)]
miss=[p for n in range(S,E+1) for p,_ in plan(n) if not os.path.exists(p)]
print('missing',len(miss),miss[:8])
if check: sys.exit()
if miss: sys.exit(1)
lin=lambda x:np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
enc=lambda x:np.where(x<=.0031308,x*12.92,1.055*np.clip(x,0,None)**(1/2.4)-.055)
GAIN=np.array([float(x) for x in os.environ.get('LEAFGAIN','1,1,1').split(',')]); G0,G1=690,798
def load(p):
    # forest frames cleaned by steady.py are preferred when they exist
    q=p.replace('final/forest','final/forest_st')
    im=np.asarray(Image.open(q if q!=p and os.path.exists(q) else p).convert('RGB')); assert im.shape==(1080,1920,3),p
    n=int(p[-8:-4])
    if 'forest' in p and n>G0 and (GAIN!=1).any():
        k=w(n,G0,G1); g=GAIN**k
        im=(np.clip(enc(lin(im/255.)*g),0,1)*255+.5).astype(np.uint8)
    return im
ff=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','24','-i','-',
 '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-preset','slow','-crf','14','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-movflags','+faststart',out],stdin=subprocess.PIPE)
for n in range(S,E+1):
    p=plan(n)
    if len(p)==1: im=load(p[0][0])
    else: im=(np.clip(enc(sum(k*lin(load(q)/255.) for q,k in p)),0,1)*255+.5).astype(np.uint8)
    ff.stdin.write(im.tobytes())
ff.stdin.close(); sys.exit(ff.wait())
