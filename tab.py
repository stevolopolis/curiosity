import re,glob,collections,statistics as st
rows=collections.defaultdict(dict)
for f in glob.glob('logs/hq_rescore-*.out'):
    jid=int(re.search(r'-(\d+)\.out$',f).group(1))
    if jid<26171971: continue
    name=re.sub(r'^logs/hq_rescore-|-\d+\.out$','',f)
    sc={int(a):int(b) for a,b in re.findall(r'step=(\d+) stage0=(\d+)/150',open(f).read())}
    m=re.match(r'(.*)-(square_circle|square)_seed(\d)$',name)
    rows[(m.group(1),m.group(2))][int(m.group(3))]=sc
for (arm,env),seeds in sorted(rows.items()):
    per={s:(st.mean([v for k,v in sc.items() if 5000<=k<=10000]) if len([k for k in sc if 5000<=k<=10000])==6 else None) for s,sc in sorted(seeds.items())}
    done=[v for v in per.values() if v is not None]
    print(f"{env:14s} {arm:55s} n={len(done)}/{len(per)} mean={st.mean(done) if done else float('nan'):6.1f} seeds="+" ".join(f"{v:.1f}" if v is not None else "-" for v in per.values()))
