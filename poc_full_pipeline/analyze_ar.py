"""Analyze AR direction correctness from a captured navigation SSE stream.

For each frame checks whether the AR guidance is CONSISTENT with reality:
  * does `direction` (path bearing to next waypoint) actually point toward the
    destination-ward path? (compare to geometry: bearing from pos to next path pt)
  * is `orientation` (yaw) reliable? (compare to the user's real movement heading
    between consecutive frames)
  * is `relative_bearing` (= direction - orientation) therefore trustworthy — i.e.
    small when walking the RIGHT way, large/±180 when walking the WRONG way?
  * does dist_to_dest fall when relative_bearing is small and rise when it is large?

Usage:  py poc_full_pipeline/analyze_ar.py /tmp/ar_stream.txt
"""
import sys, json, math

path = sys.argv[1] if len(sys.argv) > 1 else '/tmp/ar_stream.txt'
ups = []
for line in open(path, encoding='utf-8', errors='ignore'):
    line = line.strip()
    if not line.startswith('data:'):
        continue
    try:
        d = json.loads(line[5:].strip())
    except Exception:
        continue
    if d.get('type') == 'update' and d.get('position'):
        ups.append(d)

if not ups:
    print("no updates"); sys.exit()


def norm(a):
    return (a + 180) % 360 - 180


def bearing(ax, ay, bx, by):
    # bearing convention to match `direction`: determined empirically below
    return math.degrees(math.atan2(by - ay, bx - ax))


dst = ups[0].get('destination_coords')
print(f"frames={len(ups)}  dest_coords={dst}")
print(f"dist_to_dest: first={ups[0].get('dist_to_dest')}  last={ups[-1].get('dist_to_dest')}\n")

# calibrate: find offset between `direction` field and geometric bearing to the
# next path point, to learn the convention.
offs = []
for u in ups:
    p = u['position']; pa = u.get('path') or []
    if len(pa) >= 2 and u.get('direction') is not None:
        nx, ny = pa[1] if isinstance(pa[1], (list, tuple)) else (pa[1].get('x'), pa[1].get('y'))
        gb = bearing(p['x'], p['y'], nx, ny)
        offs.append(norm(u['direction'] - gb))
conv = sorted(offs)[len(offs)//2] if offs else 0.0
print(f"[calib] direction vs geometric bearing-to-next-path-point: median offset={conv:.0f}deg "
      f"(n={len(offs)}) -> convention {'matches' if abs(conv)<15 else 'rotated/negated'}\n")

print(f"{'f':>2} {'x':>5} {'y':>5} {'orient':>6} {'dir':>6} {'relB':>6} {'move':>6} "
      f"{'yawErr':>6} {'d2dst':>6} {'turn':>10} {'state':>8}")
prev = None
right_close = 0; right_far = 0
for i, u in enumerate(ups):
    p = u['position']; x, y = p['x'], p['y']
    orient = u.get('orientation'); direction = u.get('direction')
    rb = u.get('relative_bearing'); d2 = u.get('dist_to_dest')
    nt = u.get('next_turn') or {}
    turn = f"{nt.get('direction','-')}:{int(nt.get('distance',0) or 0)}" if nt else '-'
    # real movement heading (same convention as `direction` via -conv correction)
    move = None; yawerr = None
    if prev is not None:
        mb = bearing(prev[0], prev[1], x, y)
        if math.hypot(x-prev[0], y-prev[1]) > 3:  # only when actually moving
            move = norm(mb + conv)  # to `direction` convention
            if orient is not None:
                yawerr = norm(move - orient)
    # track: when |relative_bearing| small (walking right way) does dist fall?
    if prev is not None and d2 is not None and prev[2] is not None and rb is not None:
        dd = d2 - prev[2]
        if abs(rb) < 60:
            right_close += 1 if dd < 2 else 0
        elif abs(rb) > 120:
            right_far += 1 if dd > -2 else 0
    def f(v): return f"{v:6.0f}" if isinstance(v, (int, float)) else f"{str(v):>6}"
    print(f"{i:>2} {x:5.0f} {y:5.0f} {f(orient)} {f(direction)} {f(rb)} {f(move)} "
          f"{f(yawerr)} {f(d2)} {turn:>10} {str(u.get('ar_state','-')):>8}")
    prev = (x, y, d2)

print("\n[interpretation]")
print(" - yawErr = user's real movement heading - reported orientation. Near 0 = yaw good;")
print("   large/scattered = yaw noisy (AR arrow would point wrong even if path is right).")
print(" - relB small => facing toward dest path; relB ~+/-180 => facing away (AR must say turn/U-turn).")
