"""Offline recommendation experiments. All features passed here must be known at ranking time."""
from collections import defaultdict

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize


def fit(x, y):
    return LogisticRegression(C=4, max_iter=500).fit(x, y)


def chronological(x, y, times, start):
    """Only reveal votes after the entire timestamp has been scored."""
    predictions = []
    for time in np.unique(times[start:]):
        i, j = np.searchsorted(times, time, side='left'), np.searchsorted(times, time, side='right')
        scores = fit(x[:i], y[:i]).decision_function(x[i:j])
        recent = x[max(0, i-40):i]
        signs = 2*y[max(0, i-40):i]-1
        direction = normalize([(signs-signs.mean()) @ recent])[0]
        predictions.extend(zip(scores, scores + 2*x[i:j] @ direction))
    return np.array(predictions).T


def groups(rows, pairs):
    ids = {r['listing_key']: i for i, r in enumerate(rows)}
    members = defaultdict(set)
    for creator, key in pairs:
        if creator and key in ids:
            members[creator].add(ids[key])
    return [sorted(g) for g in members.values() if len(g) >= 2]


def collaborative(x, y, collections, references=None):
    """Transfer affinity across styles co-occurring in a curator's collection."""
    if not collections:
        return np.zeros(len(x)-len(y))
    k = min(32, len(y))
    model = KMeans(k, n_init=5, random_state=7).fit(x[:len(y)])
    clusters = model.predict(x)
    reference_clusters = clusters[:len(y)] if references is None else model.predict(references)
    graph = np.zeros((k,k))
    for group in collections:
        styles = np.unique(reference_clusters[group])
        if len(styles) > 1:
            graph[np.ix_(styles, styles)] += 1/(len(styles)-1)
    np.fill_diagonal(graph, 0)
    likes = np.bincount(clusters[:len(y)], weights=y-y.mean(), minlength=k)
    counts = np.bincount(clusters[:len(y)], minlength=k)
    signal = graph @ (likes/(counts+5)) / (graph.sum(1)+2)
    return signal[clusters[len(y):]]


class Discovery:
    """Ridge contextual bandit. Every fifth slot gets an uncertainty bonus."""
    def __init__(self, x, y):
        self.center = x.mean(0)
        z = normalize(x-self.center)
        self.inv = np.linalg.inv(z.T@z + 2*np.eye(z.shape[1]))
        self.mean = y.mean()
        self.weights = self.inv @ z.T @ (y-self.mean)
        self.count = 0

    def choose(self, x, explore=True):
        z = normalize(x-self.center)
        score = z @ self.weights
        if explore and self.count % 5 == 4:
            uncertainty = np.sqrt(np.maximum(0, ((z @ self.inv)*z).sum(1)))
            score += 3*uncertainty
        return int(score.argmax())

    def update(self, item, label):
        z = normalize([item-self.center])[0]
        u = self.inv @ z
        self.inv -= np.outer(u,u)/(1+z@u)
        self.weights += u*(label-self.mean-z@self.weights)/(1+z@u)
        self.count += 1


def replay(x, y, n, explore):
    """Choose ten of each successive 50 rated examples. Only chosen labels are revealed."""
    agent = Discovery(x[:n], y[:n])
    selected = []
    for start in range(n, len(x), 50):
        pool = list(range(start, min(start+50, len(x))))
        for _ in range(len(pool)//5):
            i = pool.pop(agent.choose(x[pool], explore))
            selected.append(i)
            agent.update(x[i], y[i])
    return selected
