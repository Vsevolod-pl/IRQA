import torch
from torch.nn.functional import logsigmoid


def log_prob(a, b):
    return logsigmoid(a * b)


def l_z1_log_prob(a, b, l):
    # log_prob(a, -b) == log(1-exp(log_prob(a, b)))
    return log_prob(a, b)*l + log_prob(-a, b)*(1-l)


def z_est(alex, beex, L, mask, pi=0.5):
    with torch.no_grad():
        p1 = pi*torch.exp((mask*l_z1_log_prob(alex, beex, L)).sum(dim=0))
        p0 = (1-pi)*torch.exp((mask*l_z1_log_prob(alex, beex, 1-L)).sum(dim=0))
        return torch.nan_to_num(p1/(p1+p0))


class EMer:
    def __init__(self, usrs, tasks, L, mask, pi=0.5, opt_params=dict(), device='cpu', dtype=torch.float32, **kwargs):
        self.usrs = usrs
        self.tasks = tasks

        self.pi = pi
        self.mask = mask
        self.L = torch.nan_to_num(L)
        self.alpha = torch.full((len(usrs),), 0.3, requires_grad=True)
        self.beta = torch.full((len(tasks),), 0.3, requires_grad=True)

        self.to(device=device, dtype=dtype, **kwargs) #inits alex and beex too

        self.opt = torch.optim.Adam([self.alpha, self.beta], **opt_params)

    def to(self, device='cpu', dtype=torch.float32, **kwargs):
        self.alpha = self.alpha.detach().to(device=device, dtype=dtype, **kwargs)
        self.alpha.requires_grad_(True)
        self.beta = self.beta.detach().to(device=device, dtype=dtype, **kwargs)
        self.beta.requires_grad_(True)
        self.alex = self.alpha.expand(self.L.shape[::-1]).T
        self.beex = self.beta.expand(self.L.shape)
        self.mask = self.mask.to(device=device, dtype=dtype, **kwargs)
        self.L = self.L.to(device=device, dtype=dtype, **kwargs)

    def fit(self, num_iters=100, num_grad_steps=50, rg=range):
        hist = []
        for epoch in rg(num_iters):
            with torch.no_grad():
                p_z = z_est(self.alex, self.beex, self.L, self.mask, pi=self.pi)
            
            for step in range(num_grad_steps):
                Q = p_z*((self.mask*l_z1_log_prob(self.alex, self.beex, self.L)).sum(dim=0)) +\
                    (1-p_z)*((self.mask*l_z1_log_prob(self.alex, self.beex, 1-self.L)).sum(dim=0))
                self.opt.zero_grad()
                q_loss = -Q.sum()
                if torch.isnan(q_loss):
                    break
                q_loss.backward()
                hist.append(q_loss.item())
                self.opt.step()
                
            assert not torch.isnan(q_loss), 'converge failed!'
        self.p_z = p_z
        return hist