import numpy as np, cv2, json, subprocess, sys, os
v, title, roles, outdir = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), sys.argv[4]
os.makedirs(outdir, exist_ok=True)
F=np.load(v+'_rgb.npy',mmap_mode='r'); L=np.load(v+'_labels.npy',mmap_mode='r'); Hs=np.load(v+'_H.npy')
n,H,W=L.shape
corners=np.float32([[0,0],[W,0],[W,H],[0,H]]).reshape(-1,1,2)
pts=np.concatenate([cv2.perspectiveTransform(corners,T) for T in Hs]).reshape(-1,2)
cw,ch=int(np.ceil(pts[:,0].max())),int(np.ceil(pts[:,1].max()))
VS=640/max(cw,ch); vw,vh=int(round(cw*VS/2))*2,int(round(ch*VS/2))*2           # video size (even)
MS=320/max(cw,ch); mw,mh=int(round(cw*MS)),int(round(ch*MS))                   # mask size
Sv=np.diag([VS,VS,1]); Sm=np.diag([MS,MS,1])
idmap={}; tracks=[]
for t in roles:
    tracks.append({'id':len(tracks)+1,'name':t['name'],'role':t['role']})
    for raw in t['ids']: idmap[raw]=len(tracks)
lut=np.zeros(256,np.uint8)
for k,vv in idmap.items(): lut[k]=vv
# backdrop: median of warped frames with people removed (dimmed later in the browser)
acc=[];
for i in np.linspace(0,n-1,min(n,60)).astype(int):
    g=cv2.cvtColor(np.array(F[i]),cv2.COLOR_RGB2GRAY).astype(np.float32)
    valid=((L[i]==0)).astype(np.uint8)
    valid=cv2.erode(valid,np.ones((15,15),np.uint8))
    gw=cv2.warpPerspective(g,Sv@Hs[i],(vw,vh)); vw_=cv2.warpPerspective(valid,Sv@Hs[i],(vw,vh),flags=cv2.INTER_NEAREST)
    gw[vw_==0]=np.nan; acc.append(gw)
bgm=np.nanmedian(np.stack(acc),0); bgm=np.nan_to_num(bgm,nan=0).astype(np.uint8)
# stabilized grayscale video: dimmed backdrop, the live frame window on top
p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','gray','-s',f'{vw}x{vh}','-r','30','-i','-',
    '-c:v','libx264','-preset','slow','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',f'{outdir}/video.mp4'],stdin=subprocess.PIPE)
frames=[]; cents={}
for i in range(n):
    g=cv2.cvtColor(np.array(F[i]),cv2.COLOR_RGB2GRAY)
    win=cv2.warpPerspective(np.full((H,W),255,np.uint8),Sv@Hs[i],(vw,vh),flags=cv2.INTER_NEAREST)>0
    gw=cv2.warpPerspective(g,Sv@Hs[i],(vw,vh),flags=cv2.INTER_LINEAR)
    out=(bgm*0.35).astype(np.uint8); out[win]=gw[win]
    p.stdin.write(out.tobytes())
    lab=lut[cv2.warpPerspective(np.array(L[i]),Sm@Hs[i],(mw,mh),flags=cv2.INTER_NEAREST)]
    # run-length encode each track's mask: [start, length, start, length, ...] over the flattened image
    fr={}
    for tid in np.unique(lab):
        if tid==0: continue
        flat=(lab==tid).ravel().astype(np.int8); d=np.diff(np.r_[0,flat,0])
        st=np.nonzero(d==1)[0]; en=np.nonzero(d==-1)[0]
        fr[int(tid)]=np.ravel(np.column_stack([st,en-st])).tolist()
    frames.append(fr)
    w2=cv2.warpPerspective(np.full((H,W),1,np.uint8),Sm@Hs[i],(mw,mh),flags=cv2.INTER_NEAREST)
    frames[-1]['w']=[int(v_) for v_ in cv2.boundingRect(w2)]           # camera window on the mask canvas
p.stdin.close(); p.wait()
json.dump({'title':title,'fps':30,'frames':n,'duration':n/30,'maskW':mw,'maskH':mh,'videoW':vw,'videoH':vh,'tracks':tracks,'masks':frames},
          open(f'{outdir}/data.json','w'),separators=(',',':'))
print(v,'video',vw,vh,'mask',mw,mh,'size KB',os.path.getsize(f'{outdir}/data.json')//1024, os.path.getsize(f'{outdir}/video.mp4')//1024)
