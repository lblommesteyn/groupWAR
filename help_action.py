"""Help action audit (HELP2.md, "Action definition audit"). The original action
    help = d(P0, D0) - d(P1, D1)
(P = helper, D = driver, 0 = t_d, 1 = t_d + 1.0 s) mixes the defender's own movement with the driver's. Here it is
split exactly, with the symmetric (Shapley) average over the two orders, so the parts always add up:
    own = 1/2 [(d(P0,D0) - d(P1,D0)) + (d(P0,D1) - d(P1,D1))]     defender moves, driver held fixed
    drv = 1/2 [(d(P0,D0) - d(P0,D1)) + (d(P1,D0) - d(P1,D1))]     driver moves, defender held fixed
    own + drv = help
The same split for the distance to his assigned man M (`left` = d(P1,M1) - d(P0,M0)):
    leave_own (defender's movement away from M), leave_man (M's movement away from the defender).
Also reported: defender displacement |P1 - P0|, its component toward the driver's starting spot and toward the
driver-rim segment, the man's displacement and its component in the defender's direction of travel
(following his man). Starting position (distance to driver / rim / path at t_d) stays a pre-decision covariate.
  python help_action.py test   synthetic checks
"""
import numpy as np

HOOP = np.array([41.75, 0.0])


def d(a, b):
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


def seg_dist(p, a, b):
    p, a, b = (np.asarray(x, float) for x in (p, a, b)); ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def decompose(P0, P1, D0, D1, M0, M1):
    P0, P1, D0, D1, M0, M1 = (np.asarray(x, float) for x in (P0, P1, D0, D1, M0, M1))
    own = 0.5 * ((d(P0, D0) - d(P1, D0)) + (d(P0, D1) - d(P1, D1)))
    drv = 0.5 * ((d(P0, D0) - d(P0, D1)) + (d(P1, D0) - d(P1, D1)))
    leave_own = 0.5 * ((d(P1, M0) - d(P0, M0)) + (d(P1, M1) - d(P0, M1)))
    leave_man = 0.5 * ((d(P0, M1) - d(P0, M0)) + (d(P1, M1) - d(P1, M0)))
    disp = P1 - P0; mdisp = M1 - M0
    u = (D0 - P0) / max(np.linalg.norm(D0 - P0), 1e-9)
    follow = float(np.dot(disp, mdisp) / max(np.linalg.norm(mdisp), 1e-9)) if np.linalg.norm(mdisp) > 0.5 else 0.0
    return dict(help=d(P0, D0) - d(P1, D1), own=own, drv=drv, left=d(P1, M1) - d(P0, M0), leave_own=leave_own, leave_man=leave_man,
                disp=float(np.linalg.norm(disp)), toward_driver=float(np.dot(disp, u)),
                toward_path=seg_dist(P0, D0, HOOP) - seg_dist(P1, D0, HOOP),
                man_disp=float(np.linalg.norm(mdisp)), follow_man=follow)


def test():
    ok = lambda c, m: print(('PASS ' if c else 'FAIL ') + m) or c
    res = []
    # 1. stationary defender, driver approaches him: old help > 0, own = 0
    r = decompose(P0=(30, -10), P1=(30, -10), D0=(10, 0), D1=(22, -4), M0=(25, -20), M1=(25, -20))
    res += [ok(r['help'] > 5 and abs(r['own']) < 1e-9 and abs(r['drv'] - r['help']) < 1e-9, f"stationary defender, driver approaches: help {r['help']:.1f}, own {r['own']:.1f}")]
    # 2. defender moves to a stationary driver: own = help, drv = 0
    r = decompose(P0=(30, -10), P1=(25, -6), D0=(20, 0), D1=(20, 0), M0=(25, -20), M1=(25, -20))
    res += [ok(abs(r['own'] - r['help']) < 1e-9 and abs(r['drv']) < 1e-9 and r['own'] > 0, f"defender moves, driver still: own {r['own']:.1f} = help")]
    # 3. both move: parts add up exactly
    rng = np.random.default_rng(0); worst = 0.0
    for _ in range(2000):
        P0, P1, D0, D1, M0, M1 = (rng.uniform([0, -25], [47, 25]) for _ in range(6))
        r = decompose(P0, P1, D0, D1, M0, M1)
        worst = max(worst, abs(r['own'] + r['drv'] - r['help']), abs(r['leave_own'] + r['leave_man'] - r['left']))
    res += [ok(worst < 1e-9, f"random positions: own + drv = help and leave_own + leave_man = left (max error {worst:.1e})")]
    # 4. driver moves away from a stationary defender: help < 0, own = 0
    r = decompose(P0=(30, -10), P1=(30, -10), D0=(22, -4), D1=(10, 0), M0=(25, -20), M1=(25, -20))
    res += [ok(r['help'] < 0 and abs(r['own']) < 1e-9, f"driver moves away, defender still: help {r['help']:.1f}, own 0")]
    # 5. stationary defender, his man walks away: old 'left' > 0, leave_own = 0
    r = decompose(P0=(30, -10), P1=(30, -10), D0=(10, 0), D1=(10, 0), M0=(32, -14), M1=(36, -22))
    res += [ok(r['left'] > 4 and abs(r['leave_own']) < 1e-9, f"man relocates, defender still: left {r['left']:.1f}, leave_own 0")]
    # 6. defender follows his man who cuts toward the driver's lane: own > 0 but it is following (follow_man ~ own displacement)
    r = decompose(P0=(30, -12), P1=(33, -6), D0=(15, 0), D1=(15, 0), M0=(31, -14), M1=(34, -8))
    res += [ok(r['own'] > 0 and r['follow_man'] > 0.9 * r['disp'] and abs(r['leave_own'] + r['leave_man'] - r['left']) < 1e-9,
               f"defender trails his cutting man: own {r['own']:.1f}, follow_man {r['follow_man']:.1f} of disp {r['disp']:.1f}")]
    # 7. defender leaves his man to collapse on the driver: own > 0, leave_own > 0, follow ~ 0
    r = decompose(P0=(28, -16), P1=(33, -8), D0=(22, -2), D1=(30, -2), M0=(26, -22), M1=(26, -22))
    res += [ok(r['own'] > 0 and r['leave_own'] > 0 and r['follow_man'] == 0.0, f"true help: own {r['own']:.1f}, leave_own {r['leave_own']:.1f}")]
    print('all passed' if all(res) else 'FAILURES'); return all(res)


if __name__ == '__main__':
    import sys
    sys.exit(0 if test() else 1)
