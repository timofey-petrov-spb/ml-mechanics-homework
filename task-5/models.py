"""Нейронные операторы и периодическая свёрточная сеть. Обучение на CPU."""
import ctypes
import os
import sys
import time
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn


OUT = Path(__file__).resolve().parent / "results"
WIDTH = 16
SEED = 123067
BATCH = 20
PATIENCE = 7
MAX_EPOCHS = 35


class Spectral(nn.Module):
    """m включает нулевую моду. Матрица нулевой моды вещественна."""
    def __init__(self, m):
        super().__init__()
        self.zero = nn.Parameter(torch.randn(WIDTH, WIDTH) / np.sqrt(WIDTH))
        # Общие моды обеих сетей получают одинаковую инициализацию.
        init = torch.randn(7, WIDTH, WIDTH, 2) / np.sqrt(2*WIDTH)
        self.positive = nn.Parameter(init[:m-1].clone())

    def forward(self, v):
        m = 1 + self.positive.shape[0]
        u = torch.fft.rfft(v)
        z = torch.zeros_like(u)
        z[:, :, 0] = u[:, :, 0].real @ self.zero
        z[:, :, 1:m] = torch.einsum("bik,kio->bok", u[:, :, 1:m],
                                      torch.view_as_complex(self.positive))
        return torch.fft.irfft(z, n=v.size(-1))


class FourierBlock(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.local = nn.Conv1d(WIDTH, WIDTH, 1)
        self.spectral = Spectral(m)

    def forward(self, v):
        return nn.functional.gelu(self.local(v) + self.spectral(v))


def network(key):
    if key == "cnn":
        dims = [4] + [WIDTH] * 7 + [1]
        layers = []
        for i, (cin, cout) in enumerate(zip(dims, dims[1:])):
            layers.append(nn.Conv1d(cin, cout, 11, padding=5, padding_mode="circular"))
            if i < 7:
                layers.append(nn.GELU())
        return nn.Sequential(*layers)
    m = 4 if key == "fno4" else 8
    return nn.Sequential(nn.Conv1d(4, WIDTH, 1), *(FourierBlock(m) for _ in range(4)),
                         nn.Conv1d(WIDTH, 32, 1), nn.GELU(), nn.Conv1d(32, 1, 1))


def peak_memory():
    """Пиковый рабочий набор процесса с библиотеками и данными, МиБ."""
    if os.name == "nt":
        from ctypes import wintypes as w
        class Memory(ctypes.Structure):
            _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("other", ctypes.c_size_t * 7)]
        info = Memory()
        info.cb = ctypes.sizeof(info)
        handle = ctypes.windll.kernel32.GetCurrentProcess
        handle.restype = w.HANDLE
        proc = ctypes.windll.psapi.GetProcessMemoryInfo
        proc.argtypes = [w.HANDLE, ctypes.POINTER(Memory), w.DWORD]
        if not proc(handle(), ctypes.byref(info), info.cb):
            raise ctypes.WinError()
        return info.PeakWorkingSetSize / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform=="darwin" else 1024)


def train(key, budget):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    pilot = key == "pilot"
    with np.load(OUT / "data.npz") as data:
        x = data["x"]
        u = data["u0"]
        c = (data["c"] - 0.35)/0.25
        if key == "noc":
            c = np.zeros_like(c)
        channels = np.stack(np.broadcast_arrays(u, np.sin(2*np.pi*x),
                                                  np.cos(2*np.pi*x), c[:, None]), axis=1)
        X = torch.from_numpy(channels.astype(np.float32))
        y = torch.from_numpy(data["target"].astype(np.float32))
        tr = torch.from_numpy(data["pilot_train"] if pilot else data["train"])
        va = torch.from_numpy(data["pilot_val"] if pilot else data["val"])
        test = torch.from_numpy(data["test"])
    t0, c0 = time.perf_counter(), time.process_time()
    model = network(key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=0.00015)
    records, best, best_epoch, steps = [], float("inf"), 0, 0
    stop = "limit"
    for epoch in range(1, (3 if pilot else MAX_EPOCHS)+1):
        model.train()
        for idx in tr[torch.randperm(len(tr), generator=gen)].split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = (model(X[idx])[:, 0]-y[idx]).square().mean()
            loss.backward()
            opt.step()
            steps += 1
        model.eval()
        with torch.no_grad():
            def error(indices):
                return float(torch.cat([model(X[i])[:, 0]-y[i] for i in indices.split(60)]).square().mean())
            train_loss, val_loss = error(tr), error(va)
        if not np.isfinite(train_loss+val_loss):
            raise FloatingPointError("Неконечное значение функции потерь.")
        records.append(dict(epoch=epoch, lr=opt.param_groups[0]["lr"], train_mse=train_loss,
                            val_mse=val_loss))
        scheduler.step()
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            weights = {k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch-best_epoch >= PATIENCE:
            stop = "patience"
            break
        if time.process_time()-c0 > budget:
            stop = "cpu"
            break
    model.load_state_dict(weights)
    info = dict(params=sum(p.numel() for p in model.parameters()), epochs=epoch,
                best_epoch=best_epoch, steps=steps, cpu_s=time.process_time()-c0,
                wall_s=time.perf_counter()-t0, memory_mib=peak_memory(),
                val_mse=best, stop=stop)
    if not pilot:
        with torch.no_grad():
            prediction = torch.cat([model(X[i])[:,0] for i in test.split(40)])
        np.save(OUT / f"{key}.npy", prediction.numpy())
    info["process_cpu_s"] = time.process_time()
    (OUT / f"{key}.json").write_text(json.dumps({**info,"history":records},indent=2,
                                                 allow_nan=False),encoding="utf-8")
    print(key, info, flush=True)


if __name__ == "__main__":
    train(sys.argv[1], float(sys.argv[2]))
