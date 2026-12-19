import numpy as np, heapq
from collections import defaultdict
def distinct(order,x):
    seen=set()
    first,rest=[],[]
    for i in order:
        k=x[i].tobytes()
        (rest if k in seen else first).append(i)
        seen.add(k)
    return np.array(first+rest)
def service(order,raw,uniform=False):
    # Each next slot goes to the most under-represented service stratum.
    groups=defaultdict(list)
    for i in order:
        x=raw[i]
        groups[tuple([x[15],x[16]//100,x[12],x[13]])].append(i)
    pools=list(groups.values())
    h=[(0.,g,0) for g in range(len(pools))]
    weights=[1 if uniform else np.sqrt(len(v)) for v in pools]
    out=[]
    while h:
        _,g,j=heapq.heappop(h)
        out.append(pools[g][j])
        if j+1<len(pools[g]):
            heapq.heappush(h,((j+1)/weights[g],g,j+1))
    return np.array(out)
