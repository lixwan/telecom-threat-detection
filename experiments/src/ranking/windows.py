from base import data, S, P, np
from gate import windows
a=data()
clock={}
for scene,tr,p,t in windows(a):
    clock.update({'train'+scene:tr,'pool'+scene:p,'test'+scene:t})
    np.savez(S/f'private/switch-{scene}.npz',pool=p,test=t)
np.savez(P/'clock.npz',**clock)
np.savez(S/'private/switch-may.npz',pool=np.flatnonzero(a['day']=='0508'),test=np.flatnonzero(a['day']=='0509'))
