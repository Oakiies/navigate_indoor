import json, math, sys, statistics as st
ups=[]
for line in open(sys.argv[1],encoding='utf-8',errors='ignore'):
    line=line.strip()
    if not line.startswith('data:'): continue
    try: d=json.loads(line[5:].strip())
    except: continue
    if d.get('type')=='update' and d.get('position'): ups.append(d)
def norm(a): return (a+180)%360-180
def bng(ax,ay,bx,by): return math.degrees(math.atan2(by-ay,bx-ax))
yawerrs=[]; toward=[]; away=[]; prev=None
for u in ups:
    p=u['position']; x,y=p['x'],p['y']; o=u.get('orientation'); rb=u.get('relative_bearing'); d2=u.get('dist_to_dest')
    if prev:
        px,py,pd=prev
        if math.hypot(x-px,y-py)>3 and o is not None:
            yawerrs.append(abs(norm(norm(bng(px,py,x,y)-1)-o)))
        if d2 is not None and pd is not None and rb is not None:
            dd=d2-pd
            if abs(rb)<60: toward.append(dd<1)
            elif abs(rb)>120: away.append(dd>-1)
    prev=(x,y,d2)
print(f"yaw reliability (moving frames n={len(yawerrs)}): median|yawErr|={st.median(yawerrs):.0f}deg  "
      f"good(<15)={100*sum(e<15 for e in yawerrs)/len(yawerrs):.0f}%  bad(>30)={100*sum(e>30 for e in yawerrs)/len(yawerrs):.0f}%")
print(f"AR correctness: facing-TOWARD(relB<60)->dist fell {100*sum(toward)/len(toward):.0f}% (n={len(toward)}) | "
      f"facing-AWAY(relB>120)->dist rose {100*sum(away)/len(away):.0f}% (n={len(away)})")
print(f"min dist_to_dest reached = {min(u['dist_to_dest'] for u in ups):.0f}px  "
      f"arrived frames={sum(1 for u in ups if u.get('ar_state')=='arrived')}")
