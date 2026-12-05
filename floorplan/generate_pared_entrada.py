import cv2, numpy as np
U='/root/.claude/uploads/01553a60-b9bb-5987-831c-34fef29ff3a6/'
ref=cv2.imread(U+'56e97c51-image.png').astype(np.float32)
room=cv2.imread(U+'a5bf47a1-image.jpg').astype(np.float32)
H,W=room.shape[:2]
# --- extract emblem shape from the reference ---
x0,y0,x1,y1=320,400,745,860
crop=ref[y0:y1,x0:x1]
m=(crop.mean(axis=2)<165).astype(np.uint8)
m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
n,lab,st,_=cv2.connectedComponentsWithStats(m)
k=1+np.argmax(st[1:,4]); m=(lab==k).astype(np.uint8)
m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
ys,xs=np.where(m>0); m=m[ys.min():ys.max()+1, xs.min():xs.max()+1].astype(np.float32)
face=np.median(crop[ys.min():ys.max()+1, xs.min():xs.max()+1][m>0],axis=0)
# supersampled smooth alpha
S=4; big=cv2.resize(m,(m.shape[1]*S,m.shape[0]*S),interpolation=cv2.INTER_LINEAR)
big=cv2.GaussianBlur(big,(0,0),S*0.8); big=(big>0.5).astype(np.float32)
lh,lw=m.shape
pad=int(lw*0.25)
A=np.zeros((lh*S+2*pad*S,lw*S+2*pad*S),np.float32); A[pad*S:pad*S+lh*S,pad*S:pad*S+lw*S]=big
A=cv2.resize(A,(lw+2*pad,lh+2*pad),interpolation=cv2.INTER_AREA)
# halo in logo space (backlit, spills slightly downward)
sh=np.roll(A,int(lh*0.012),axis=0)
halo=0.8*cv2.GaussianBlur(sh,(0,0),lw*0.012)+0.7*cv2.GaussianBlur(sh,(0,0),lw*0.035)+0.35*cv2.GaussianBlur(sh,(0,0),lw*0.08)
halo=np.clip(halo,0,1.3)
# --- wall plane: metric rect -> image quad ---
rng=np.random.default_rng(3)
# --- 1. rectify the clean wallpaper mural from the empty-room photo ---
Dm,Hm=1.7,2.6
Hw=cv2.getPerspectiveTransform(np.float32([[0,0],[Dm,0],[Dm,Hm],[0,Hm]]),
                               np.float32([[0,290],[240,432],[240,1012],[0,1290]]))
ppm=330
Sinv=np.float32([[1/ppm,0,0],[0,1/ppm,0],[0,0,1]])
TW,TH=int(Dm*ppm),int(Hm*ppm)
T=cv2.warpPerspective(room,Hw@Sinv,(TW,TH),flags=cv2.WARP_INVERSE_MAP*0+cv2.INTER_CUBIC) if False else None
# warpPerspective maps src->dst with M; we need dst(texture)->src(room): use inverse flag
T=cv2.warpPerspective(room,Hw@Sinv,(TW,TH),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP)
T=T[int(0.01*TH):int(0.985*TH), int(0.01*TW):int(0.99*TW)]          # trim edge pixels
bl=cv2.GaussianBlur(T,(0,0),2.0); T=np.clip(T*1.6-bl*0.6,0,255)      # gentle sharpen
TH,TW=T.shape[:2]
# --- 2. new wall geometry (full-res coords of the new photo) ---
tgt=cv2.imread(U+'1b6a1b41-image.png').astype(np.float32)
H,W=tgt.shape[:2]
Wm,Hm2=1.55,3.35
wq=np.float32([[25,200],[1100,-200],[1100,2480],[25,2225]])
Hn=cv2.getPerspectiveTransform(np.float32([[0,0],[Wm,0],[Wm,Hm2],[0,Hm2]]),wq)
# mural scaled to the full wall height, centred horizontally
k=Hm2/(TH/ppm); off=(Wm-k*TW/ppm)/2
Smur=np.float32([[k/ppm,0,off],[0,k/ppm,0],[0,0,1]])
mur=cv2.warpPerspective(T,Hn@Smur,(W,H),flags=cv2.INTER_CUBIC)
wall=np.zeros((H,W),np.float32); cv2.fillPoly(wall,[np.round(wq).astype(np.int32)],1.0)
wall=cv2.GaussianBlur(wall,(0,0),0.8)
# relight to this photo: smooth light field fitted on bare wall pixels (board excluded)
board=np.zeros((H,W),np.uint8); cv2.fillPoly(board,[np.int32([[110,950],[960,860],[1060,2556],[140,2556]])],1)
yy,xx=np.mgrid[0:H,0:W].astype(np.float32); u,v=xx/W-.5,yy/H-.5
terms=[np.ones_like(u)]+[u**i*v**j for i in range(4) for j in range(4-i) if i+j]
sel=(wall>0.9)&(board==0); sel[:300]=False
Am=np.stack([t[sel] for t in terms],1)
light=np.zeros_like(tgt)
for c in range(3):
    co,*_=np.linalg.lstsq(Am,tgt[...,c][sel],rcond=None)
    light[...,c]=sum(cf*t for cf,t in zip(co,terms))
wallref=np.median(tgt[sel],axis=0)
gain=light/wallref                                  # spatial light falloff
tint=wallref/wallref.mean(); tint=0.55+0.45*tint     # partial white balance of this photo
murlit=mur*gain*tint*(wallref.mean()/200.0)
out=tgt*(1-wall[...,None])+murlit*wall[...,None]
# --- 3. rebuild skirting + floor where the leaning board stood ---
def line_y(x,p,q): return p[1]+(q[1]-p[1])*(x-p[0])/(q[0]-p[0])
sk_top=lambda x: line_y(x,(25,2225),(1100,2480))
sk_h=110
skcol=np.median(tgt[2245:2320,45:130].reshape(-1,3),axis=0)
flcol=tgt[2420:2556,20:140]
fill=np.zeros((H,W),np.uint8); cv2.fillPoly(fill,[np.int32([[100,2200],[1060,2440],[1100,2556],[100,2556]])],1)
xs_=np.arange(W,dtype=np.float32)[None,:]; top=sk_top(xs_)
skm=((yy>=top)&(yy<top+sk_h)&(fill>0)); flm=((yy>=top+sk_h)&(fill>0))
fl_tile=np.tile(flcol,(H//flcol.shape[0]+1,W//flcol.shape[1]+1,1))[:H,:W]
fl_tile=cv2.GaussianBlur(fl_tile,(0,0),1.2)*0.6+np.median(flcol.reshape(-1,3),axis=0)*0.4
out[skm]=skcol*np.clip(1-(yy[skm]-top.repeat(H,0)[skm])/sk_h*0.06,0.9,1)[:,None]
out[flm]=fl_tile[flm]
sline=((yy>=top+sk_h-2)&(yy<top+sk_h+1)&(fill>0)); out[sline]*=0.8
# keep the low socket on top of the wallpaper
sock=tgt[2150:2230,222:292]; out[2150:2230,222:292]=sock
# --- 4. backlit emblem: 0.66 m wide, centred, centre 1.55 m above the floor ---
Lw_m=0.66; Lh_m=Lw_m*lh/lw; cu,cv_=Wm/2,Hm2-1.55
sc=Lw_m/lw
S2W=np.float32([[sc,0,cu-Lw_m/2-pad*sc],[0,sc,cv_-Lh_m/2-pad*sc],[0,0,1]])
M=Hn@S2W
a=cv2.warpPerspective(A,M,(W,H),flags=cv2.INTER_LINEAR)
hl=cv2.warpPerspective(halo,M,(W,H),flags=cv2.INTER_LINEAR)[...,None]
out=out+np.array([120,195,255],np.float32)*hl*0.6
out=out*(1+0.26*hl)
rim=np.clip(cv2.GaussianBlur(a,(0,0),4.0)*1.6-a,0,1)[...,None]
out=out+np.array([175,225,255],np.float32)*rim*0.35
def shift(img,dx,dy=0):
    return cv2.warpAffine(img,np.float32([[1,0,dx],[0,1,dy]]),(W,H))
D=7
side=np.zeros_like(a)
for i in range(1,D+1): side=np.maximum(side,shift(a,-0.6*i,0.5*i))
fa=shift(a,-0.6*D,0.5*D)
lum=cv2.GaussianBlur(cv2.cvtColor(np.clip(out,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32),(0,0),40)
shade=np.clip(lum/np.median(lum[a>0.5]),0.9,1.08)[...,None]
fcol=face*(tint*(wallref.mean()/200.0))*0.95
out=out*(1-side[...,None])+(fcol*0.62*shade)*side[...,None]
ys_=np.where(fa>0.5)[0]; g=np.clip((yy-ys_.min())/(ys_.max()-ys_.min()+1),0,1)
out=out*(1-fa[...,None])+(fcol*shade*(1.06-0.12*g)[...,None])*fa[...,None]
topedge=np.clip(fa-shift(fa,0,2),0,1)[...,None]
out=out+np.array([40,45,50],np.float32)*topedge*0.8
out=out+rng.normal(0,1.5,(H,W,1)).astype(np.float32)*wall[...,None]
out=np.clip(out,0,255).astype(np.uint8)
cv2.imwrite('/home/user/NEW/floorplan/pared-entrada-logo.jpg',out,[cv2.IMWRITE_JPEG_QUALITY,93])
cv2.imwrite('w3_small.jpg',cv2.resize(out,(590,1278),interpolation=cv2.INTER_AREA))
print('ok',T.shape,wallref)
