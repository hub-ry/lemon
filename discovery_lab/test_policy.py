import numpy as np
from sklearn.preprocessing import normalize

from discovery_lab.policy import Discovery, chronological, collaborative, groups, replay


def sample():
    x = normalize(np.random.default_rng(7).normal(size=(100, 8)))
    return x, np.arange(100)%2


def test_timestamp_ties():
    x, y = sample()
    times = np.arange(100)//5
    before = chronological(x,y,times,80)
    y[83:] = 1-y[83:]
    np.testing.assert_allclose(before[:,:5],chronological(x,y,times,80)[:,:5])


def test_update():
    x,y = sample()
    a = Discovery(x[:50],y[:50])
    a.update(x[50],1)
    z = normalize(x[:51]-a.center)
    expected = np.linalg.solve(z.T@z+2*np.eye(8),z.T@(np.r_[y[:50],1]-a.mean))
    np.testing.assert_allclose(a.weights,expected)


def test_replay():
    x,y = sample()
    chosen = replay(x,y,50,True)
    assert len(set(chosen))==10 and min(chosen)>=50
    assert chosen[:4]==replay(x,y,50,False)[:4]


def test_external_collections():
    x,y = sample()
    refs = x[:40]
    pairs = [('a','0'),('a','1'),('a','1'),('b','2'),('b','unknown')]
    assert groups([{'listing_key':str(i)} for i in range(40)],pairs)==[[0,1]]
    assert not collaborative(x,y[:80],[]).any()
    result = collaborative(x,y[:80],[list(range(40))],refs)
    assert result.shape==(20,) and np.any(result)
