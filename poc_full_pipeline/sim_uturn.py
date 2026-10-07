"""Replay a captured stream through the OLD vs NEW U-turn logic to check that
'turn around' now covers the real wrong-way frames without false-firing when the
user is actually making progress.

wrong-way frame  = dist_to_dest rose vs previous (user getting farther)
right-way frame  = dist_to_dest fell
"""
import json, sys
ups=[]
for line in open(sys.argv[1],encoding='utf-8',errors='ignore'):
    line=line.strip()
    if not line.startswith('data:'): continue
    try: d=json.loads(line[5:].strip())
    except: continue
    if d.get('type')=='update' and d.get('relative_bearing') is not None:
        ups.append(d)

def run(on, off, lag):
    relAbs=0.0; uturn=False; states=[]
    for u in ups:
        r=abs(u['relative_bearing']); relAbs += (r-relAbs)*lag
        if uturn and relAbs<off: uturn=False
        elif (not uturn) and relAbs>on: uturn=True
        # 'show turn-around' also covers overshoot state (backend) with relAbs>off
        show = uturn or (u.get('ar_state')=='overshoot' and relAbs>off)
        states.append(show)
    return states

def score(states):
    wrong_hit=wrong_tot=false_fire=right_tot=0
    prev=None
    for u,s in zip(ups,states):
        d=u.get('dist_to_dest')
        if prev is not None and d is not None:
            dd=d-prev
            if dd>1.5:   # walking away
                wrong_tot+=1; wrong_hit+= 1 if s else 0
            elif dd<-1.5:  # walking toward (right way)
                right_tot+=1; false_fire+= 1 if s else 0
        prev=d
    return wrong_hit,wrong_tot,false_fire,right_tot

for name,(on,off,lag) in [('OLD (140/110, lag0.2)',(140,110,0.2)),('NEW (118/90, lag0.32)',(118,90,0.32))]:
    wh,wt,ff,rt=score(run(on,off,lag))
    print(f"{name:26s}  turn-around on WRONG-WAY frames: {wh}/{wt} ({100*wh/max(wt,1):.0f}%)  "
          f"false-fire on RIGHT-WAY frames: {ff}/{rt} ({100*ff/max(rt,1):.0f}%)")
