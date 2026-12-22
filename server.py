"""3-camera panorama dashboard server.

  python server.py                      -> http://localhost:8000  (serves index.html + POST /calibrate)
  python server.py a.jpg b.jpg c.jpg    -> self-check: print the calibration for 3 frames given in any order

Calibration: finds which camera is left/middle/right and the yaw/pitch/roll of the side cameras
relative to the middle one, by aligning image gradients in the overlap. Camera model and angle
convention are the same as the shader in index.html (x right, y up, z forward; yaw > 0 looks right).
"""
import sys, json, base64, itertools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import numpy as np, cv2
from scipy.optimize import minimize


def M(yaw, pitch, roll):  # world -> camera, degrees; same order as shader toCam
    y, p, r = np.radians([yaw, pitch, roll])
    c, s = np.cos(y), np.sin(y); Ry = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    c, s = np.cos(p), np.sin(p); Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    c, s = np.cos(r), np.sin(r); Rz = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def grad(im, scale, sigma):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if scale != 1: g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (0, 0), sigma).astype(np.float32)
    return np.dstack([cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)])


def scorer(gs, gm, tx, step):
    """Returns score(yaw, pitch, roll): gradient correlation between the middle image and the side
    image re-projected into it, over the pixels both cameras see."""
    h, w = gm.shape[:2]; A = w / h
    # ponytail: the bottom 30% is ignored - the table the rig stands on is so close that it shifts a lot
    # between cameras (parallax) and would pull the fit away from the room. Mid-distance furniture is kept
    # on purpose: aligning only the far wall left chairs doubled at the seam. Change this band if the rig moves.
    xs, ys = np.meshgrid(np.arange(2, w - 2, step, dtype=np.float32), np.arange(0.04 * h, 0.7 * h, step, dtype=np.float32))
    shp = xs.shape; xs, ys = xs.ravel(), ys.ravel()
    rm = np.stack([(2 * xs / w - 1) * tx, (1 - 2 * ys / h) * tx / A, np.ones_like(xs)], 1)
    tgt = gm[ys.astype(int), xs.astype(int)]
    need = 0.04 * len(xs)  # at least ~4% of the image width must overlap

    def score(yaw, pitch, roll):
        c = rm @ M(yaw, pitch, roll).T
        z = np.maximum(c[:, 2], 1e-6)
        px = ((c[:, 0] / z / tx + 1) * w / 2).astype(np.float32); py = ((1 - c[:, 1] / z / (tx / A)) * h / 2).astype(np.float32)
        ok = (c[:, 2] > 0) & (px > 2) & (px < w - 3) & (py > 2) & (py < h - 3)
        if ok.sum() < need: return -1.0
        a = cv2.remap(gs, px.reshape(shp), py.reshape(shp), cv2.INTER_LINEAR).reshape(-1, 2)[ok].ravel(); b = tgt[ok].ravel()
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    return score


def coarse(gs, gm, side, fov, tx):
    """Grid search. side=-1: gs is the camera to the LEFT of gm, +1: to the right."""
    sc = scorer(gs, gm, tx, 3); best = (-1.0, 0.0, 0.0)
    for yaw, pitch in itertools.product(side * np.arange(0.45 * fov, 0.97 * fov, 0.25), np.arange(-5, 5.01, 0.5)):
        s = sc(yaw, pitch, 0)
        if s > best[0]: best = (s, float(yaw), float(pitch))
    return best


def calibrate(frames, fov):
    assert len(frames) == 3 and all(f is not None and f.shape == frames[0].shape for f in frames), 'need 3 frames of equal size'
    tx = np.tan(np.radians(fov) / 2)
    gc = [grad(f, 0.5, 3) for f in frames]
    # 1) order: left[a][b] = how well "a sits left of b" fits
    left = {(a, b): coarse(gc[a], gc[b], -1, fov, tx) for a, b in itertools.permutations(range(3), 2)}
    order = max(itertools.permutations(range(3)), key=lambda o: left[o[0], o[1]][0] + left[o[1], o[2]][0])
    l, m, r = order
    # 2) fine alignment of each side camera against the middle one at full resolution
    gf = {i: grad(frames[i], 1, 2) for i in order}; out = {'order': list(order), 'score': []}
    for name, s, side in (('left', l, -1), ('right', r, 1)):
        _, y0, p0 = left[s, m] if side < 0 else coarse(gc[s], gc[m], 1, fov, tx)
        sc = scorer(gf[s], gf[m], tx, 2)
        res = minimize(lambda v: -sc(*v), [y0, p0, 0], method='Nelder-Mead',
                       options={'initial_simplex': [[y0, p0, 0], [y0 + .3, p0, 0], [y0, p0 + .3, 0], [y0, p0, 1.0]],
                                'xatol': 0.01, 'fatol': 1e-4, 'maxiter': 300})
        out[name] = [round(float(v), 2) for v in res.x]; out['score'].append(round(-float(res.fun), 3))
    return out


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')  # F5 always gets the current index.html
        super().end_headers()

    def do_POST(self):
        if self.path != '/calibrate': return self.send_error(404)
        try:
            n = int(self.headers.get('Content-Length', 0))
            if not 0 < n < 30_000_000: raise ValueError('bad request size')
            req = json.loads(self.rfile.read(n))
            frames = [cv2.imdecode(np.frombuffer(base64.b64decode(u.split(',', 1)[1]), np.uint8), cv2.IMREAD_COLOR) for u in req['frames']]
            fov = float(req['fov'])
            if not 10 <= fov <= 150: raise ValueError('fov out of range')
            body, code = json.dumps(calibrate(frames, fov)).encode(), 200
        except Exception as e:
            body, code = json.dumps({'error': str(e)}).encode(), 400
        self.send_response(code); self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)


if __name__ == '__main__':
    if len(sys.argv) == 4:
        print(json.dumps(calibrate([cv2.imread(p) for p in sys.argv[1:]], 40.05)))
    else:
        print('http://localhost:8000', flush=True)
        ThreadingHTTPServer(('127.0.0.1', 8000), Handler).serve_forever()
