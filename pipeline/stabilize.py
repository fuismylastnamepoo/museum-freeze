"""Hold the camera still in software.
For each frame, estimate the camera motion from the room (walls, floor, statues), with the people masked out,
chain frame-to-frame homographies, and map every frame onto the view of a reference frame on one fixed canvas.
Outputs the stabilized grayscale frames and label masks, plus the canvas geometry.
"""
import numpy as np, cv2, sys, json

def estimate(F, L, ref=None):
    n, H, W = L.shape
    orb = cv2.ORB_create(3000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in F]
    keep = [cv2.erode((l == 0).astype(np.uint8) * 255, np.ones((25, 25), np.uint8)) for l in L]  # never use people
    kp = [orb.detectAndCompute(g, k) for g, k in zip(gray, keep)]
    rel = [np.eye(3)]                                  # rel[i]: frame i -> frame i-1
    inl = [0]
    for i in range(1, n):
        (k0, d0), (k1, d1) = kp[i - 1], kp[i]
        Hm = np.eye(3); ni = 0
        if d0 is not None and d1 is not None and len(k0) > 20 and len(k1) > 20:
            m = sorted(bf.match(d1, d0), key=lambda x: x.distance)[:800]
            if len(m) >= 12:
                p1 = np.float32([k1[x.queryIdx].pt for x in m]); p0 = np.float32([k0[x.trainIdx].pt for x in m])
                A, msk = cv2.estimateAffinePartial2D(p1, p0, method=cv2.RANSAC, ransacReprojThreshold=2.5)
                if A is not None: Hm, ni = np.vstack([A, [0, 0, 1]]), int(msk.sum())
        rel.append(Hm); inl.append(ni)
    # cumulative: frame i -> frame 0
    cum = [np.eye(3)]
    for i in range(1, n): cum.append(cum[-1] @ rel[i])
    ref = n - 1 if ref is None else ref
    Rinv = np.linalg.inv(cum[ref])
    to_ref = [Rinv @ c for c in cum]                  # frame i -> reference frame
    return to_ref, inl

def canvas_for(to_ref, W, H, max_side):
    corners = np.float32([[0, 0], [W, 0], [W, H], [0, H]]).reshape(-1, 1, 2)
    pts = np.concatenate([cv2.perspectiveTransform(corners, T) for T in to_ref]).reshape(-1, 2)
    x0, y0 = np.floor(pts.min(0)); x1, y1 = np.ceil(pts.max(0))
    s = max_side / max(x1 - x0, y1 - y0)
    S = np.array([[s, 0, -x0 * s], [0, s, -y0 * s], [0, 0, 1]])
    cw, ch = int(round((x1 - x0) * s)), int(round((y1 - y0) * s))
    return S, cw, ch
