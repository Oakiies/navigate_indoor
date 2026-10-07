"""Deterministic, localization-free check of the AR turn-guidance logic.

Walks a virtual, noise-free user exactly along every computed route on a
floor (every room -> every other room) and checks that next_turn_info /
path_turn_angle report the correct turn direction at the correct place.
This is decoupled from camera-pose noise (covered elsewhere by the
localization benchmark) so it isolates whether the NAVIGATION LOGIC itself
is right — independent of how noisy the pose estimate is.

Run from navigate_indoor/:  .venv/Scripts/python.exe ar_turn_geometry_test.py [floor]
"""
import math
import sys
from services.floor_service import initialize_system, set_active_floor
from services.state import state
from services.nav_service import compute_navigation_route
from core import navigation as nav

FLOORS = sys.argv[1:] if len(sys.argv) > 1 else ['floor1', 'floor2', 'floor3', 'floor4', 'floor5']
STEP = 3.0          # px, dense sampling along the route
TURN_FAR = 70.0      # frontend constant (ar_view.js) — turn card starts easing in
REACT = 5.0          # px of "reaction slack" before the corner itself


def true_corners(path_coords, min_angle=30.0):
    """Ground-truth corners from the RAW path polyline, independent of
    next_turn_info: each vertex where heading changes >= min_angle, with its
    arc-length distance from the start and true sign (+1 right / -1 left,
    same convention as next_turn_info: image px, y-down)."""
    pc = nav._strip_start_stub(path_coords)
    corners = []
    arc = 0.0
    for i in range(1, len(pc) - 1):
        arc += math.hypot(pc[i][0] - pc[i - 1][0], pc[i][1] - pc[i - 1][1])
        ax, ay = pc[i][0] - pc[i - 1][0], pc[i][1] - pc[i - 1][1]
        bx, by = pc[i + 1][0] - pc[i][0], pc[i + 1][1] - pc[i][1]
        if (ax == 0 and ay == 0) or (bx == 0 and by == 0):
            continue
        a1 = math.degrees(math.atan2(ay, ax)); a2 = math.degrees(math.atan2(by, bx))
        d = ((a2 - a1 + 180.0) % 360.0) - 180.0
        if abs(d) >= min_angle:
            corners.append({'arc': arc, 'dir': 1 if d > 0 else -1, 'angle': d, 'at': pc[i]})
    return corners


def walk_points(path_coords, step=STEP):
    """(x, y, arc) samples along the polyline from start to end."""
    out = []
    arc = 0.0
    pts = path_coords
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(1, int(seg // step))
        for k in range(n):
            t = k / n
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, arc + seg * t))
        arc += seg
    out.append((pts[-1][0], pts[-1][1], arc))
    return out


def run_floor(FLOOR):
    set_active_floor(FLOOR)
    nodes = nav.get_nodes_for_floor(state.building_nodes, FLOOR)
    rooms = [(nid, d) for nid, d in nodes.items() if d.get('name')]
    print(f'\n=== {FLOOR}: {len(rooms)} named nodes ===')

    n_pairs = 0
    n_corners = 0
    missed = []       # ground-truth corner never correctly signalled
    wrong_dir = []     # signalled, but with the WRONG direction
    false_pos = []     # signalled a corner that isn't near any real corner

    for sid, sdata in rooms:
        for did, ddata in rooms:
            if sid == did:
                continue
            sx, sy = sdata['x'], sdata['y']
            route = compute_navigation_route(FLOOR, sx, sy, ddata['name'], FLOOR)
            if not route or not route.get('path_coords') or len(route['path_coords']) < 2:
                continue
            pc = route['path_coords']
            n_pairs += 1
            corners = true_corners(pc)
            samples = walk_points(pc)

            for c in corners:
                n_corners += 1
                near = [s for s in samples if c['arc'] - TURN_FAR <= s[2] <= c['arc'] - REACT]
                if not near:
                    continue
                seen_dir = None
                for (x, y, arc) in near:
                    ntinfo = nav.next_turn_info(x, y, pc)
                    if ntinfo and ntinfo['dist'] < 90:
                        seen_dir = ntinfo['dir']
                        if seen_dir == c['dir']:
                            break
                if seen_dir is None:
                    missed.append((sdata['name'], ddata['name'], c))
                elif seen_dir != c['dir']:
                    wrong_dir.append((sdata['name'], ddata['name'], c, seen_dir))

            # false positives: sample far from EVERY true corner (>90px arc away
            # from all of them) and check next_turn_info doesn't fire close-range.
            for (x, y, arc) in samples:
                if any(abs(arc - c['arc']) < 90 for c in corners):
                    continue
                ntinfo = nav.next_turn_info(x, y, pc)
                if ntinfo and ntinfo['dist'] < 40:
                    false_pos.append((sdata['name'], ddata['name'], x, y, ntinfo))

    print(f'routes tested={n_pairs}  ground-truth corners={n_corners}')
    print(f'MISSED (never signalled within {TURN_FAR:.0f}px): {len(missed)}')
    for it in missed[:15]:
        print('  ', it)
    print(f'WRONG DIRECTION: {len(wrong_dir)}')
    for it in wrong_dir[:15]:
        print('  ', it)
    print(f'FALSE POSITIVE (signalled near a straight stretch): {len(false_pos)}')
    seen = set()
    for it in false_pos[:15]:
        key = (it[0], it[1])
        if key in seen:
            continue
        seen.add(key)
        print('  ', it)
    return n_pairs, n_corners, len(missed), len(wrong_dir), len(false_pos)


def main():
    print('init...', flush=True)
    initialize_system()
    totals = []
    for f in FLOORS:
        totals.append((f,) + run_floor(f))
    print('\n=== SUMMARY ===')
    for f, np_, nc, nm, nw, nf in totals:
        print(f'{f}: routes={np_} corners={nc} missed={nm} wrong_dir={nw} false_pos={nf}')


if __name__ == '__main__':
    main()
