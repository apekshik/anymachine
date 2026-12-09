"""Do the soles (or leg links) pass through each other? Per rollout: frames in which two sole rectangles overlap in
plan while less than 0.3 m apart in height, and the smallest gap between them (m; negative = overlap depth).

    python multi/overlap.py multi/runs/redstar/r2s [more runs]
"""
import sys, os, glob
import numpy as np


def gap(A, B):
    """Separation of two convex quads (4,2) by the separating-axis test: > 0 apart, < 0 overlap depth."""
    best = -1e9
    for P in (A, B):
        for i in range(4):
            e = P[(i + 1) % 4] - P[i]; n = np.array([e[1], -e[0]]); n = n / (np.linalg.norm(n) + 1e-12)
            a, b = A @ n, B @ n
            best = max(best, max(b.min() - a.max(), a.min() - b.max()))
    return best


def check(npz):
    z = np.load(npz, allow_pickle=True)
    c = z['corners']; F = c.shape[1]
    g = []; n = 0
    for t in range(len(c)):
        m = 1e9
        for i in range(F):
            for j in range(i + 1, F):
                if abs(c[t, i, :, 2].mean() - c[t, j, :, 2].mean()) < 0.3:
                    m = min(m, gap(c[t, i, :, :2], c[t, j, :, :2]))
        g.append(m); n += m < 0
    return n, len(c), (min(g) if g else None)


for run in sys.argv[1:]:
    out = []
    for f in sorted(glob.glob(os.path.join(run, 'rollouts', '*.npz'))):
        n, T, m = check(f)
        out.append('%s %d/%d min %.3f' % (os.path.basename(f)[:-4], n, T, m))
    print(run, '|', '; '.join(out))
