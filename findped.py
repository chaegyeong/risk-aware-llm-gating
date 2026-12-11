import json,re,math,glob
L='/data/leecg1219/vlmgate/LMDrive/langauto/'
s=json.load(open('/data/leecg1219/vlmgate/LMDrive/leaderboard/data/official/all_towns_traffic_scenarios_public.json'))
trig={}
for t in s['available_scenarios']:
    for town,lst in t.items():
        for sc in lst:
            if sc['scenario_type'] in ('Scenario3','Scenario4'):
                for e in sc['available_event_configurations']:
                    tr=e['transform']; trig.setdefault(town,[]).append((float(tr['x']),float(tr['y']),sc['scenario_type']))
def dseg(px,py,ax,ay,bx,by):
    dx,dy=bx-ax,by-ay; l2=dx*dx+dy*dy
    t=0 if l2==0 else max(0,min(1,((px-ax)*dx+(py-ay)*dy)/l2)); return math.hypot(px-(ax+t*dx),py-(ay+t*dy))
for xml in sorted(glob.glob(L+'benchmark_*.xml')):
    for r in re.findall(r'<route .*?</route>',open(xml).read(),flags=re.S):
        rid=re.search(r'id="(\d+)"',r).group(1); town=re.search(r'town="(\w+)"',r).group(1)
        wp=[(float(a),float(b)) for a,b in re.findall(r'<waypoint[^>]*x="([-\d.]+)"[^>]*y="([-\d.]+)"',r)]
        hits=[]
        for (x,y,ty) in trig.get(town,[]):
            d=min(dseg(x,y,*wp[i],*wp[i+1]) for i in range(len(wp)-1)) if len(wp)>1 else 1e9
            if d<4: hits.append((ty,round(d,1)))
        if hits: print(f"{xml.split('/')[-1]:26s} route {rid:>3} {town:8s} hits {hits}")
