import torch
import torch.nn as nn
from torch.optim import Optimizer
import math


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    logits:  (..., vocab_size)  —— 模型输出的未归一化分数
    targets: (...)              —— 每个位置的正确 token ID
    返回标量平均损失。
    """
    # 数值稳定：先减最大值
    max_logits = logits.max(dim=-1, keepdim=True).values
    shifted = logits - max_logits
    log_sum_exp = torch.log(torch.exp(shifted).sum(dim=-1, keepdim=True))
    log_probs = shifted - log_sum_exp  # log_softmax

    # 取 target 对应的 log prob
    # log_probs: (..., vocab_size), targets: (...)
    target_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return -target_log_probs.mean()


class AdamW(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad

                # 惰性初始化状态
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                m = state["exp_avg"]
                v = state["exp_avg_sq"]
                state["step"] += 1
                t = state["step"]

                # 更新一阶、二阶矩
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # bias correction
                bias_correction1 = 1 - beta1 ** t
                bias_correction2 = 1 - beta2 ** t
                step_size = lr / bias_correction1

                # 参数更新：解耦权重衰减 + 自适应步长
                # p -= lr * wd * p   （解耦，不经过 m/v）
                p.mul_(1 - lr * wd)
                denom = (v.sqrt() / (bias_correction2 ** 0.5)).add_(eps)
                p.addcdiv_(m, denom, value=-step_size)

        return loss
    
def clip_grad_norm_(parameters, max_norm: float, eps: float = 1e-6):
    """按全局 L2 范数裁剪梯度，原地修改。"""
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    total_norm = torch.sqrt(sum((g ** 2).sum() for g in grads))
    clip_coef = max_norm / (total_norm + eps)
    if clip_coef < 1:
        for g in grads:
            g.mul_(clip_coef)
    return total_norm


def get_lr_cosine_schedule(it: int, max_learning_rate: float, min_learning_rate: float,
                           warmup_iters: int, cosine_cycle_iters: int) -> float:
    """warmup 线性上升，之后余弦衰减到 min_lr。"""
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters
    if it > cosine_cycle_iters:
        return min_learning_rate
    progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
    cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))
    return min_learning_rate + cosine_factor * (max_learning_rate - min_learning_rate)


def save_checkpoint(model, optimizer, iteration, out):
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
    }, out)

def load_checkpoint(src, model, optimizer):
    ckpt = torch.load(src)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt["iteration"]