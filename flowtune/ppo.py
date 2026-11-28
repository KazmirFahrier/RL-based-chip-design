"""Minimal PPO with invalid-action masking, in plain numpy.

Small on purpose: no deep-learning framework is needed to get started, and
every line is inspectable. Once torch is available, the same FlowTuneEnv works
with sb3-contrib's MaskablePPO (the mask is in info["action_mask"] and
env.action_mask()).
"""
import numpy as np


class MLP:
    def __init__(self, sizes, rng, out_scale=0.01):
        self.W, self.b = [], []
        for i, (a, c) in enumerate(zip(sizes[:-1], sizes[1:])):
            scale = out_scale if i == len(sizes) - 2 else np.sqrt(2.0 / a)
            self.W.append(rng.normal(0, scale, (a, c)))
            self.b.append(np.zeros(c))

    @property
    def params(self):
        return self.W + self.b

    def forward(self, x):
        self.acts = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
            self.acts.append(x)
        return x

    def backward(self, dout):
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        d = dout
        for i in reversed(range(len(self.W))):
            if i < len(self.W) - 1:
                d = d * (1 - self.acts[i + 1] ** 2)
            gW[i] = self.acts[i].T @ d
            gb[i] = d.sum(0)
            d = d @ self.W[i].T
        return gW + gb


class Adam:
    def __init__(self, params, lr):
        self.p, self.lr, self.t = params, lr, 0
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]

    def step(self, grads, max_norm=0.5):
        norm = np.sqrt(sum(float((g ** 2).sum()) for g in grads))
        clip = min(1.0, max_norm / (norm + 1e-8))
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            g = g * clip
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


def masked_probs(logits, mask):
    z = np.where(mask, logits, -1e9)
    z = z - z.max(-1, keepdims=True)
    p = np.exp(z) * mask
    return p / p.sum(-1, keepdims=True)


class PPOAgent:
    def __init__(self, obs_dim, n_actions, hidden=64, lr=3e-4, gamma=0.999, lam=0.95,
                 clip=0.2, ent_coef=0.01, epochs=4, batch=256, reward_scale=10.0, seed=0):
        self.rng = np.random.default_rng(seed)
        self.pi = MLP([obs_dim, hidden, hidden, n_actions], self.rng)
        self.vf = MLP([obs_dim, hidden, hidden, 1], self.rng, out_scale=1.0)
        self.opt_pi, self.opt_vf = Adam(self.pi.params, lr), Adam(self.vf.params, lr)
        self.gamma, self.lam, self.clip, self.ent_coef = gamma, lam, clip, ent_coef
        self.epochs, self.batch, self.reward_scale = epochs, batch, reward_scale

    def act(self, obs, mask, greedy=False):
        p = masked_probs(self.pi.forward(obs[None]), mask[None])[0]
        a = int(p.argmax()) if greedy else int(self.rng.choice(len(p), p=p))
        return a, float(np.log(p[a] + 1e-12))

    def collect(self, env, seed):
        """Play one episode. Returns a trajectory dict and the session score."""
        obs, info = env.reset(seed=seed)
        O, M, A, LP, R = [], [], [], [], []
        done = False
        while not done:
            mask = info["action_mask"]
            a, lp = self.act(obs, mask)
            O.append(obs), M.append(mask), A.append(a), LP.append(lp)
            obs, r, done, _, info = env.step(a)
            R.append(r * self.reward_scale)
        O, R = np.array(O, dtype=np.float64), np.array(R)
        V = self.vf.forward(O)[:, 0]
        adv, last = np.zeros_like(R), 0.0
        for t in reversed(range(len(R))):
            nxt = V[t + 1] if t + 1 < len(R) else 0.0
            delta = R[t] + self.gamma * nxt - V[t]
            adv[t] = last = delta + self.gamma * self.lam * last
        traj = dict(obs=O, mask=np.array(M), act=np.array(A), logp=np.array(LP),
                    adv=adv, ret=adv + V)
        return traj, info["improvement"]

    def update(self, trajs):
        d = {k: np.concatenate([t[k] for t in trajs]) for k in trajs[0]}
        adv = (d["adv"] - d["adv"].mean()) / (d["adv"].std() + 1e-8)
        n = len(adv)
        for _ in range(self.epochs):
            for idx in np.array_split(self.rng.permutation(n), max(1, n // self.batch)):
                o, m, a = d["obs"][idx], d["mask"][idx], d["act"][idx]
                b = len(idx)
                p = masked_probs(self.pi.forward(o), m)
                logp = np.log(p[np.arange(b), a] + 1e-12)
                ratio = np.exp(logp - d["logp"][idx])
                ad = adv[idx]
                active = ~(((ratio > 1 + self.clip) & (ad > 0)) | ((ratio < 1 - self.clip) & (ad < 0)))
                g_logp = -(ad * ratio * active) / b
                onehot = np.zeros_like(p)
                onehot[np.arange(b), a] = 1.0
                dlogits = g_logp[:, None] * (onehot - p)
                logp_all = np.log(np.where(p > 0, p, 1.0))
                ent = -(p * logp_all).sum(-1, keepdims=True)
                dlogits += self.ent_coef * p * (logp_all + ent) / b
                self.opt_pi.step(self.pi.backward(dlogits))
                v = self.vf.forward(o)[:, 0]
                self.opt_vf.step(self.vf.backward(((v - d["ret"][idx]) / b)[:, None]))

    def save(self, path):
        np.savez(path, **{f"p{i}": x for i, x in enumerate(self.pi.params)},
                 **{f"v{i}": x for i, x in enumerate(self.vf.params)})

    def load(self, path):
        z = np.load(path)
        for i, x in enumerate(self.pi.params):
            x[...] = z[f"p{i}"]
        for i, x in enumerate(self.vf.params):
            x[...] = z[f"v{i}"]
        return self


def train(make_env, iters=200, sessions_per_iter=8, seed=0, log_every=10, **kw):
    """Train on designs with seeds >= 1_000_000 (evaluation uses small seeds)."""
    from .env import N_ACTIONS, OBS_DIM
    env = make_env()
    agent = PPOAgent(OBS_DIM, N_ACTIONS, seed=seed, **kw)
    next_seed, log = 1_000_000 + seed * 100_000, []
    for it in range(1, iters + 1):
        trajs, scores = [], []
        for _ in range(sessions_per_iter):
            t, s = agent.collect(env, next_seed)
            next_seed += 1
            trajs.append(t), scores.append(s)
        agent.update(trajs)
        log.append(float(np.mean(scores)))
        if log_every and it % log_every == 0:
            print(f"iter {it:4d}  mean improvement {np.mean(log[-log_every:]):.4f}", flush=True)
    return agent, log
