"""One-to-one lidar association shared by the actor and the offline warning test."""
import math
import numpy as np
from t917_risk import UV
import t948_predict as old


def norm(v):
    return math.hypot(*v)


class Track:
    def __init__(self, k, pos, radius):
        self.k, self.pos, self.r = k, pos, radius
        self.vel = np.zeros(2)
        self.hist = [(k, pos)]
        self.hits = 1
        self.full = k
        self.width = 3

    def at(self, k):
        return self.pos + (.2*(k-self.k))*self.vel

    def update(self, k, pos, width):
        dt = .2*(k-self.k)
        recent = (pos-self.pos)/dt
        self.hist = [(j,b) for j,b in self.hist if k-j<=4]
        if self.hist:
            j, b = self.hist[0]
            v = (pos-b)/(.2*(k-j))
        else:
            v = recent
        # Retain a longer baseline for noisy range, reset on resolved speed changes.
        if self.hits >= 3 and norm(recent-self.vel)>.048 and dt<=.21:
            self.hist = [(self.k, self.pos)]
            v = recent
        self.k, self.pos, self.vel, self.width = k, pos, v, width
        self.hist.append((k,pos))
        self.hits += 1
        if width >= 3:
            self.full = k


def partial(track, pts, k, origin):
    """A sparse arc can extend a track only. It cannot instantiate a pedestrian."""
    target = track.at(k)
    if len(pts)==2:
        m = pts.mean(0)
        u = pts[1]-pts[0]
        chord = norm(u)
        if not 1.e-6 < chord < 2*track.r:
            return None
        d = np.array([-u[1],u[0]])/chord
        d *= math.sqrt(max(0.,track.r**2-.25*chord**2))
        pos = m+d if d@(m-origin)>0 else m-d
    else:
        # Resolve distance along the old heading if the beam constrains it.
        # A grazing beam with ambiguous motion does not reset track age.
        if norm(track.vel)<.045:
            return None
        u = track.vel/norm(track.vel)
        z = pts[0]-track.pos
        disc = track.r**2 - float(z@z) + float(z@u)**2
        if disc < (.32*track.r)**2:
            return None
        choices = [track.pos+(z@u+sign*math.sqrt(disc))*u for sign in (-1,1)]
        pos = min(choices,key=lambda b:norm(b-target))
    if any((pos-b)@(b-origin)<-1.e-6 for b in pts):
        return None
    return pos


class Memory:
    def __init__(self):
        self.k = -1
        self.yaw = 0.
        self.tracks = []

    def associate(self, k, full, small, origin):
        alive = [q for q in self.tracks if k-q.k<=20 and k-q.full<=50]
        used = set()
        for width,obs in [(3,full),(2,[v for v in small if len(v)==2]),(1,[v for v in small if len(v)==1])]:
            edges = []
            for i,q in enumerate(alive):
                if i in used:
                    continue
                dt = .2*(k-q.k)
                for j,o in enumerate(obs):
                    if width==3:
                        pos,r = o
                        if abs(r-q.r)>.025:
                            continue
                    else:
                        if q.hits<2 or dt>1.:
                            continue
                        pos,r = partial(q,o,k,origin),q.r
                        if pos is None:
                            continue
                    gap = norm(pos-q.at(k))
                    if gap>.082+.045*dt or norm(pos-q.pos)>.38*dt:
                        continue
                    edges.append((gap+.5*abs(q.r-r),i,j,pos))
            matched = set()
            for _,i,j,pos in sorted(edges,key=lambda e:e[:3]):
                if i in used or j in matched:
                    continue
                alive[i].update(k,pos,width)
                used.add(i)
                matched.add(j)
            if width==3:
                new = [Track(k,b,r) for j,(b,r) in enumerate(full) if j not in matched]
        self.tracks = alive + new

    def read(self, state):
        self.k += 1
        x = state.astype(float)
        if self.k:
            self.yaw += .4*x[55]
        c,s = math.cos(self.yaw),math.sin(self.yaw)
        rot = np.array([[c,s],[-s,c]])
        ego = -10*x[51:53]@rot
        origin = ego+.48*rot[0]
        ranges = x[:48]*6
        ids = np.flatnonzero(ranges<4.7)
        groups = np.split(ids,np.flatnonzero((np.diff(ids)>1)|(abs(np.diff(ranges[ids]))>.38))+1)
        small = [origin+(UV[idx]*ranges[idx,None])@rot for idx in groups if 0<len(idx)<3]
        self.associate(self.k,list(old.arcs(x,ego,rot)),small,origin)
        return ego,rot


def features(states):
    memory = Memory()
    out = []
    for state in states:
        ego, rot = memory.read(state)
        items = [(q.k,q.pos,q.vel,q.r) for q in memory.tracks if q.hits>=2]
        out.append(old.summarize(items,memory.k,ego,rot,state.astype(float)))
    return np.array(out)


class History:
    """Keep the existing visible-object branch and supplement missing moving arcs."""
    def __init__(self, live):
        self.live, self.memory = live, Memory()
        self.added = []

    def read(self,q):
        direct = self.live.read(q)
        ego,rot = self.memory.read(q.packet)
        k = self.memory.k
        result = list(direct)
        for tr in self.memory.tracks:
            if tr.hits<5 or not .055<norm(tr.vel)<.35:
                continue
            if tr.k==k and tr.width>=3:
                continue
            pos = tr.at(k)
            xy = (pos-ego)@rot.T
            v = tr.vel@rot.T
            if norm(xy)>2.5 or xy@v>=0 or any(norm(xy-a[1])<.26 for a in result):
                continue
            # Same velocity units and two-scale input as the frozen learned displacement head.
            result.append((pos,xy,np.tile(v/.2,2),rot))
        self.added.append(len(result)-len(direct))
        return result


def make(L,theta):
    import t935_frozen as actor
    q = actor.make(L,theta)
    reset = q.reset_noise
    def clear():
        reset()
        q.track = History(q.track)
    q.reset_noise = clear
    return q


def synthetic():
    m = Memory()
    origin = np.zeros(2)
    r = .238
    for k in range(6):
        full = [(np.array([2.,.8-.032*k]),r), (np.array([2.,-.8+.032*k]),r)]
        m.associate(k,full[::(-1 if k%2 else 1)],[],origin)
    first, second = m.tracks
    assert first.vel[1]<0<second.vel[1]
    m.associate(6,[(np.array([2.,.608]),r)],[],origin)
    assert second in m.tracks and second.k==5
    center = np.array([2.,-.576])
    chord = np.array([center+[-math.sqrt(r*r-.03**2),u] for u in [-.03,.03]])
    m.associate(7,[(np.array([2.,.576]),r)],[chord],origin)
    assert second.k==7 and norm(second.pos-center)<1.e-10
    m.associate(8,[(np.array([2.,.544]),r),(np.array([2.,-.608]),r)],[],origin)
    assert second.vel[1]<0 and len(m.tracks)==2
    for k in range(9,30):
        m.associate(k,[],[],origin)
    assert not m.tracks
    m.associate(30,[],[chord,chord[:1]],origin)
    assert not m.tracks
    return dict(equal_radius=True,dropout=True,chord=True,reversal=True,expiry=True,no_sparse_birth=True)
