import numpy as np, subprocess, json, sys, cv2
from ultralytics import YOLO
src, out = sys.argv[1], sys.argv[2]
W, H = 540, 960                                  # portrait working size (videos carry a 90° rotation)
raw = subprocess.run(['ffmpeg','-v','error','-i',src,'-vf',f'scale={W}:{H}','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True).stdout
F = np.frombuffer(raw,np.uint8).reshape(-1,H,W,3); print(src, F.shape)
np.save(out+'_rgb.npy', F)
model = YOLO('yolo11m-seg.pt')
tracks = []                                      # per frame: list of (id, conf, mask)
masks = np.zeros((len(F),H,W),np.uint8)          # label image: 0 = none, else track id
confs = {}
for i,f in enumerate(F):
    r = model.track(f[...,::-1], persist=True, classes=[0], tracker='bytetrack.yaml', imgsz=960, conf=0.25, verbose=False, retina_masks=True)[0]
    if r.masks is None or r.boxes.id is None: continue
    ids = r.boxes.id.int().tolist(); cs = r.boxes.conf.tolist(); md = r.masks.data.cpu().numpy()
    order = np.argsort([m.sum() for m in md])[::-1]          # larger first, smaller (front) painted later
    for k in order:
        m = cv2.resize(md[k],(W,H),interpolation=cv2.INTER_NEAREST)>0.5
        masks[i][m] = ids[k]; confs.setdefault(ids[k],[]).append(round(cs[k],2))
np.save(out+'_labels.npy', masks)
print({k:(len(v), round(float(np.mean(v)),2)) for k,v in confs.items()})
