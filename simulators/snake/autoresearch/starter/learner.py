"""Editable plain PPO: outcome reward, shared trunk with a value head, clipped loss, per-trajectory GAE."""
import torch
import torch.nn.functional as F

from policy import masked


def make_optimizer(policy, config):
    fused = next(policy.parameters()).is_cuda
    return torch.optim.Adam(policy.parameters(), lr=config['learning_rate'], eps=1e-5, fused=fused)


def advantages(reward, done, value, next_value, gamma, lam):
    """GAE over (T, R) rollouts; a trajectory ends where `done` is set (the game finished at that step)."""
    T = reward.shape[0]
    adv = torch.zeros_like(reward)
    acc = torch.zeros_like(reward[0])
    for t in reversed(range(T)):
        live = (~done[t]).float()
        delta = reward[t] + gamma * live * next_value[t] - value[t]
        acc = delta + gamma * lam * live * acc
        adv[t] = acc
    return adv, adv + value


def learn(policy, optimizer, data, config):
    """data: (T, R, ...) tensors board, scalars, safe, action, logp, value, reward, done, and next_value (T, R)."""
    adv, ret = advantages(data['reward'], data['done'], data['value'], data['next_value'],
                          config['gamma'], config['gae_lambda'])
    n = adv.numel()
    flat = {k: data[k].reshape((n,) + data[k].shape[2:]) for k in ('board', 'scalars', 'safe', 'action', 'logp')}
    adv, ret = adv.reshape(n), ret.reshape(n)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    mb = n // config['minibatches']
    dtype = torch.bfloat16 if config.get('compute_dtype') == 'bfloat16' and adv.is_cuda else None
    sums = torch.zeros(5, device=adv.device)
    steps = 0
    for _ in range(config['epochs']):
        order = torch.randperm(n, device=adv.device)
        for k in range(config['minibatches']):
            ix = order[k * mb:(k + 1) * mb]
            with torch.autocast(adv.device.type, dtype=dtype, enabled=dtype is not None):
                logits, value = policy(flat['board'][ix], flat['scalars'][ix])
            logits = masked(logits.float(), flat['safe'][ix])
            logp_all = F.log_softmax(logits, 1)
            lp = logp_all.gather(1, flat['action'][ix, None]).squeeze(1)
            ratio = torch.exp(lp - flat['logp'][ix])
            a = adv[ix]
            pg = -torch.min(ratio * a, ratio.clamp(1 - config['clip'], 1 + config['clip']) * a).mean()
            vl = 0.5 * (value.float() - ret[ix]).pow(2).mean()
            p = logp_all.exp()
            entropy = -(p * logp_all.clamp(min=-1e4)).sum(1).mean()
            loss = pg + config['value_coef'] * vl - config['entropy_coef'] * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), config['max_grad_norm'])
            optimizer.step()
            kl = ((ratio - 1) - (lp - flat['logp'][ix])).mean()
            sums += torch.stack([loss.detach(), pg.detach(), vl.detach(), entropy.detach(), kl.detach()])
            steps += 1
    m = (sums / steps).tolist()
    return dict(loss=m[0], policy_loss=m[1], value_loss=m[2], entropy=m[3], kl=m[4], updates=steps)
