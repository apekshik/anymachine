"""A small PPO (clipped surrogate, GAE, adaptive learning rate on KL) for batched GPU environments."""
import torch
import torch.nn as nn


class RunningNorm(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.register_buffer('mean', torch.zeros(n)); self.register_buffer('var', torch.ones(n)); self.register_buffer('count', torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x):
        b = x.shape[0]; m = x.mean(0); v = x.var(0, unbiased=False)
        tot = self.count + b
        d = m - self.mean
        self.var.copy_((self.var * self.count + v * b + d * d * self.count * b / tot) / tot)
        self.mean.copy_(self.mean + d * b / tot); self.count.copy_(tot)

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-10, 10)


def mlp(i, hidden, o):
    layers, p = [], i
    for h in hidden:
        layers += [nn.Linear(p, h), nn.ELU()]; p = h
    layers.append(nn.Linear(p, o))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, num_obs, num_act, hidden=(256, 256, 128), init_std=0.5):
        super().__init__()
        self.norm = RunningNorm(num_obs)
        self.actor = mlp(num_obs, hidden, num_act)
        self.critic = mlp(num_obs, hidden, 1)
        self.log_std = nn.Parameter(torch.full((num_act,), float(torch.log(torch.tensor(init_std)))))

    def dist(self, obs):
        mu = self.actor(self.norm(obs))
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def value(self, obs):
        return self.critic(self.norm(obs)).squeeze(-1)

    @torch.no_grad()
    def act_mean(self, obs):
        return self.actor(self.norm(obs))


class PPO:
    def __init__(self, ac, cfg, device):
        self.ac, self.c, self.device = ac, cfg, device
        self.lr = cfg['lr']
        self.opt = torch.optim.Adam(ac.parameters(), lr=self.lr)

    def update(self, buf, last_value):
        c = self.c
        obs, act, logp, rew, done, val, tout = buf['obs'], buf['act'], buf['logp'], buf['rew'], buf['done'], buf['val'], buf['tout']
        T, N = rew.shape
        rew = rew + c['gamma'] * val * tout                         # bootstrap on time-outs
        adv = torch.zeros_like(rew); last = torch.zeros(N, device=self.device)
        nv = last_value
        for t in reversed(range(T)):
            nd = 1.0 - done[t]
            delta = rew[t] + c['gamma'] * nv * nd - val[t]
            last = delta + c['gamma'] * c['lam'] * nd * last
            adv[t] = last; nv = val[t]
        ret = adv + val
        f = lambda x: x.reshape(T * N, *x.shape[2:])
        obs, act, logp, adv, ret, val = f(obs), f(act), f(logp), f(adv), f(ret), f(val)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = T * N; mb = n // c['minibatches']
        stats = dict(kl=0.0, vloss=0.0, ploss=0.0); k = 0
        for _ in range(c['epochs']):
            perm = torch.randperm(n, device=self.device)
            for i in range(c['minibatches']):
                idx = perm[i * mb:(i + 1) * mb]
                dist = self.ac.dist(obs[idx])
                lp = dist.log_prob(act[idx]).sum(-1)
                ratio = (lp - logp[idx]).exp()
                with torch.no_grad():
                    kl = (logp[idx] - lp).mean().clamp(min=0).item()
                    if kl > 2 * c['target_kl']: self.lr = max(1e-5, self.lr / 1.5)
                    elif kl < 0.5 * c['target_kl']: self.lr = min(1e-3, self.lr * 1.5)
                    for g in self.opt.param_groups: g['lr'] = self.lr
                pl = -torch.min(ratio * adv[idx], ratio.clamp(1 - c['clip'], 1 + c['clip']) * adv[idx]).mean()
                v = self.ac.value(obs[idx])
                vc = val[idx] + (v - val[idx]).clamp(-c['clip'], c['clip'])
                vl = torch.max((v - ret[idx]) ** 2, (vc - ret[idx]) ** 2).mean()
                loss = pl + c['value_coef'] * vl - c['entropy'] * dist.entropy().sum(-1).mean()
                self.opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), 1.0)
                self.opt.step()
                with torch.no_grad():
                    self.ac.log_std.clamp_(min=c.get('min_log_std', -2.3), max=0.0)
                stats['kl'] += kl; stats['vloss'] = stats['vloss'] + vl.detach(); stats['ploss'] = stats['ploss'] + pl.detach(); k += 1
        return {a: float(b) / k for a, b in stats.items()}
