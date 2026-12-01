import argparse
import copy
import csv
import json
import os
import time

import gymnasium as gym
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# min/max из d4rl/infos.py
REF_SCORES = {
    "hopper": (-20.272305, 3234.3),
    "halfcheetah": (-280.178953, 12135.0),
    "walker2d": (1.629008, 4592.3),
}
GYM_ENVS = {"hopper": "Hopper-v4", "halfcheetah": "HalfCheetah-v4", "walker2d": "Walker2d-v4"}


def load_dataset(path):
    with h5py.File(path, "r") as f:
        data = {k: f[k][:] for k in ["observations", "actions", "rewards", "terminals", "timeouts", "next_observations"]}
    # без шагов timeout
    keep = data["timeouts"] < 0.5
    return {
        "obs": data["observations"][keep].astype(np.float32),
        "act": data["actions"][keep].astype(np.float32),
        "rew": data["rewards"][keep].astype(np.float32),
        "done": data["terminals"][keep].astype(np.float32),
        "next_obs": data["next_observations"][keep].astype(np.float32),
        "raw_rew": data["rewards"],
        "raw_end": np.logical_or(data["terminals"], data["timeouts"]),
    }


def episode_returns(rewards, ends):
    returns, cur = [], 0.0
    for r, e in zip(rewards, ends):
        cur += float(r)
        if e:
            returns.append(cur)
            cur = 0.0
    if cur != 0.0:
        returns.append(cur)
    return np.array(returns)


def mlp(inp, out, hidden=256):
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))


class TwinQ(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1)
        self.q2 = mlp(obs_dim + act_dim, 1)

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = mlp(obs_dim, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def dist(self, obs):
        mean = torch.tanh(self.net(obs))
        std = self.log_std.clamp(-5.0, 2.0).exp()
        return torch.distributions.Normal(mean, std)

    def act(self, obs):
        return torch.tanh(self.net(obs))


def expectile_loss(diff, tau):
    w = torch.where(diff > 0, tau, 1 - tau)
    return (w * diff ** 2).mean()


class IQL:
    def __init__(self, obs_dim, act_dim, args, device):
        self.q = TwinQ(obs_dim, act_dim).to(device)
        self.q_target = copy.deepcopy(self.q).requires_grad_(False)
        self.v = mlp(obs_dim, 1).to(device)
        self.actor = Actor(obs_dim, act_dim).to(device)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=args.lr)
        self.v_opt = torch.optim.Adam(self.v.parameters(), lr=args.lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=args.lr)
        self.actor_sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.actor_opt, args.steps)
        self.tau = args.expectile
        self.beta = args.beta
        self.gamma = args.discount
        self.polyak = args.polyak

    def update(self, obs, act, rew, done, next_obs):
        with torch.no_grad():
            q1_t, q2_t = self.q_target(obs, act)
            q_t = torch.min(q1_t, q2_t)

        v = self.v(obs).squeeze(-1)
        adv = q_t - v
        v_loss = expectile_loss(adv, self.tau)
        self.v_opt.zero_grad()
        v_loss.backward()
        self.v_opt.step()

        # AWR, новая V
        with torch.no_grad():
            adv_new = q_t - self.v(obs).squeeze(-1)
            weights = torch.exp(self.beta * adv_new).clamp(max=100.0)
        log_prob = self.actor.dist(obs).log_prob(act).sum(-1)
        actor_loss = -(weights * log_prob).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        self.actor_sched.step()

        with torch.no_grad():
            target = rew + self.gamma * (1 - done) * self.v(next_obs).squeeze(-1)
        q1, q2 = self.q(obs, act)
        q_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.q_opt.zero_grad()
        q_loss.backward()
        self.q_opt.step()

        with torch.no_grad():
            for p, p_t in zip(self.q.parameters(), self.q_target.parameters()):
                p_t.mul_(1 - self.polyak).add_(self.polyak * p)

        return {"v_loss": v_loss.item(), "q_loss": q_loss.item(), "actor_loss": actor_loss.item(),
                "adv_mean": adv.mean().item(), "q_mean": q_t.mean().item()}


def evaluate(actor, env, episodes, device, seed):
    returns = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        total, finished = 0.0, False
        while not finished:
            with torch.no_grad():
                a = actor.act(torch.tensor(obs, dtype=torch.float32, device=device)).cpu().numpy()
            obs, r, term, trunc, _ = env.step(a)
            total += r
            finished = term or trunc
        returns.append(total)
    return np.array(returns)


def normalize(ret, domain):
    lo, hi = REF_SCORES[domain]
    return 100 * (ret - lo) / (hi - lo)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="hopper-medium-v2")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--expectile", type=float, default=0.7)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--polyak", type=float, default=0.005)
    parser.add_argument("--eval_every", type=int, default=10_000)
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    domain = args.env.split("-")[0]

    name, rest = args.env.split("-", 1)
    fname = f"{name}_{rest.replace('-v2', '').replace('-', '_')}-v2.hdf5"
    data = load_dataset(os.path.join(args.data_dir, fname))
    print(f"{args.env}: {len(data['obs'])} transitions, device {device}")

    # нормировка из IQL
    rets = episode_returns(data["raw_rew"], data["raw_end"])
    scale = 1000.0 / (rets.max() - rets.min())
    print(f"dataset returns: min {rets.min():.1f}, max {rets.max():.1f}, mean {rets.mean():.1f}, "
          f"normalized mean {normalize(rets.mean(), domain):.1f}")

    obs = torch.tensor(data["obs"], device=device)
    act = torch.tensor(data["act"], device=device).clamp(-1 + 1e-5, 1 - 1e-5)
    rew = torch.tensor(data["rew"] * scale, dtype=torch.float32, device=device)
    done = torch.tensor(data["done"], device=device)
    next_obs = torch.tensor(data["next_obs"], device=device)
    n = len(obs)

    try:
        env = gym.make(GYM_ENVS[domain])
    except gym.error.Error:
        # нет v4
        env = gym.make(GYM_ENVS[domain].replace("v4", "v5"))
    print("eval env:", env.spec.id)
    agent = IQL(obs.shape[1], act.shape[1], args, device)

    os.makedirs(args.out, exist_ok=True)
    tag = f"iql_{args.env}_tau{args.expectile}_beta{args.beta}_seed{args.seed}"
    log_file = open(os.path.join(args.out, tag + ".csv"), "w", newline="")
    writer = csv.writer(log_file)
    writer.writerow(["step", "score_mean", "score_std", "return_mean", "q_mean", "v_loss", "q_loss", "actor_loss"])

    start = time.time()
    scores = []
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n, (args.batch,), device=device)
        info = agent.update(obs[idx], act[idx], rew[idx], done[idx], next_obs[idx])

        if step % args.eval_every == 0:
            returns = evaluate(agent.actor, env, args.eval_episodes, device, seed=args.seed * 1000)
            norm = normalize(returns, domain)
            scores.append(norm.mean())
            writer.writerow([step, norm.mean(), norm.std(), returns.mean(), info["q_mean"],
                             info["v_loss"], info["q_loss"], info["actor_loss"]])
            log_file.flush()
            print(f"step {step}: score {norm.mean():.1f} +- {norm.std():.1f}, "
                  f"q {info['q_mean']:.1f}, {(time.time() - start) / 60:.1f} min")

    log_file.close()
    torch.save(agent.actor.state_dict(), os.path.join(args.out, tag + "_actor.pt"))
    summary = {
        "env": args.env, "seed": args.seed, "expectile": args.expectile, "beta": args.beta,
        "steps": args.steps, "final_score": float(scores[-1]),
        "last10_mean": float(np.mean(scores[-10:])), "best_score": float(np.max(scores)),
        "minutes": (time.time() - start) / 60,
    }
    with open(os.path.join(args.out, tag + ".json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(summary)


if __name__ == "__main__":
    main()
