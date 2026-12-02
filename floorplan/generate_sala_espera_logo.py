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
Dm,Hm=1.7,2.6           # visible wallpaper depth, height (m)
quad=np.float32([[0,290],[240,432],[240,1012],[0,1290]])  # near-top, far-top, far-bottom, near-bottom
src=np.float32([[0,0],[Dm,0],[Dm,Hm],[0,Hm]])
Hw=cv2.getPerspectiveTransform(src,quad)
Lw_m=0.66; Lh_m=Lw_m*lh/lw; cu,cv_=Dm*0.5,Hm-1.55
pw,ph=A.shape[1],A.shape[0]
sc=Lw_m/lw
S2W=np.float32([[sc,0,cu-Lw_m/2-pad*sc],[0,sc,cv_-Lh_m/2-pad*sc],[0,0,1]])
M=Hw@S2W
# --- target photo (waiting area): register the old empty-room photo onto it ---
new=cv2.imread(U+'2b3dbff9-image.jpg').astype(np.float32)
sift=cv2.SIFT_create(6000)
g1=cv2.cvtColor(room.astype(np.uint8),cv2.COLOR_BGR2GRAY); g2=cv2.cvtColor(new.astype(np.uint8),cv2.COLOR_BGR2GRAY)
mk=np.zeros_like(g1); mk[:850,:]=255
k1,d1=sift.detectAndCompute(g1,mk); k2,d2=sift.detectAndCompute(g2,None)
ms=cv2.BFMatcher().knnMatch(d1,d2,k=2); good=[a_ for a_,b_ in ms if a_.distance<0.7*b_.distance]
p1=np.float32([k1[g.queryIdx].pt for g in good]); p2=np.float32([k2[g.trainIdx].pt for g in good])
Hon,inl=cv2.findHomography(p1,p2,cv2.RANSAC,3.0); print('matches',len(good),int(inl.sum()))
H,W=new.shape[:2]
old_w=cv2.warpPerspective(room,Hon,(W,H))
diff=np.abs(cv2.GaussianBlur(old_w,(0,0),2)-cv2.GaussianBlur(new,(0,0),2)).max(axis=2)
visible=cv2.GaussianBlur((diff<45).astype(np.float32),(0,0),1.5)
room=new
M=Hon@M
a=cv2.warpPerspective(A,M,(W,H),flags=cv2.INTER_LINEAR)*visible
hl=(cv2.warpPerspective(halo,M,(W,H),flags=cv2.INTER_LINEAR)*visible)[...,None]
# --- backlit glow on the wall (stronger, with a hot rim right at the letter edge) ---
out=room+np.array([120,195,255],np.float32)*hl*0.6
out=out*(1+0.26*hl)
rim=np.clip(cv2.GaussianBlur(a,(0,0),2.0)*1.6-a,0,1)[...,None]
out=out+np.array([175,225,255],np.float32)*rim*0.35
# --- standoff: the letter sits ~3 cm off the wall, so its side edge shows toward the room (image right) ---
D=4
def shift(img,dx,dy=0):
    Mt=np.float32([[1,0,dx],[0,1,dy]]); return cv2.warpAffine(img,Mt,(W,H))
side=np.zeros_like(a)
for i in range(1,D+1): side=np.maximum(side,shift(a,i,-0.25*i))
fa=shift(a,D,-0.25*D)
lum=cv2.GaussianBlur(cv2.cvtColor(room.astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32),(0,0),25)
shade=np.clip(lum/np.median(lum[a>0.5]),0.85,1.1)[...,None]
out=out*(1-side[...,None])+(face*0.62*shade)*side[...,None]
# face: flat taupe with a soft top-light gradient and a crisp lit top edge
yy=np.arange(H,dtype=np.float32)[:,None]
ys_=np.where(fa>0.5)[0]; g=np.clip((yy-ys_.min())/(ys_.max()-ys_.min()+1),0,1)
grad=(1.06-0.12*g)[...,None]
col=face*0.98*shade*grad
out=out*(1-fa[...,None])+col*fa[...,None]
topedge=np.clip(fa-shift(fa,0,1),0,1)[...,None]
out=out+np.array([40,45,50],np.float32)*topedge*0.8
out=np.clip(out,0,255).astype(np.uint8)
cv2.imwrite('/home/user/NEW/floorplan/sala-espera-logo.jpg',out,[cv2.IMWRITE_JPEG_QUALITY,93])
cv2.imwrite('wl_zoom.png',out[250:1350,0:420])
print('ok',face)
