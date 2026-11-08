"""Behaviour cloning on the cleaned demos; writes ~/runs/data/bc_clean.pt (net.* keys, same normalisation as train_bc_rl)."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
import train_bc_rl as T

O, A = T.load_demos()
om, os_, am, as_ = O.mean(0), O.std(0) + 1e-8, A.mean(0), A.std(0) + 1e-8
S = torch.tensor(T.norm(O, om, os_), device=T.DEV); Y = torch.tensor((A - am) / as_, dtype=torch.float32, device=T.DEV)
n = len(S); idx = torch.randperm(n, device=T.DEV); val, tr = idx[: n // 20], idx[n // 20:]
net = T.Actor(am, as_).to(T.DEV)
opt = torch.optim.Adam(net.net.parameters(), lr=3e-4, weight_decay=1e-5)
EP = 40; sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP)
best = 1e9
for ep in range(EP):
    net.train(); perm = tr[torch.randperm(len(tr), device=T.DEV)]
    for i in range(0, len(perm), 512):
        j = perm[i:i + 512]
        loss = torch.nn.functional.smooth_l1_loss(net.net(S[j]), Y[j])
        opt.zero_grad(); loss.backward(); opt.step()
    sched.step(); net.eval()
    with torch.no_grad(): v = torch.nn.functional.smooth_l1_loss(net.net(S[val]), Y[val]).item()
    if v < best:
        best = v; torch.save({k: x for k, x in net.state_dict().items() if k.startswith("net.")}, os.path.expanduser("~/runs/data/bc_clean.pt"))
    if ep % 5 == 4: print(f"epoch {ep+1} val={v:.4f} best={best:.4f}", flush=True)
