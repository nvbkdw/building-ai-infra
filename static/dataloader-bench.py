import time, random
from concurrent.futures import ThreadPoolExecutor
import torch
from torch.utils.data import Dataset, DataLoader


class RemoteDataset(Dataset):
    """Each sample costs one remote read with ~150 ms latency."""

    def __init__(self, n, latency=0.15, max_inflight=32):
        self.n, self.latency, self.max_inflight = n, latency, max_inflight
        self._pool = None  # created lazily inside each worker process

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        time.sleep(self.latency)  # stand-in for an S3 GET
        return torch.full((1024,), i)

    def __getitems__(self, indices):  # called once per batch by the fetcher
        if self._pool is None:
            self._pool = ThreadPoolExecutor(self.max_inflight)
        return list(self._pool.map(self.__getitem__, indices))


class SequentialDataset(RemoteDataset):
    __getitems__ = None  # fetcher falls back to [dataset[i] for i in indices]


class SlowTailDataset(RemoteDataset):
    """Batched reads, but 2% of batches hit a 2 s slow read."""

    def __getitems__(self, indices):
        if random.Random(indices[0]).random() < 0.02:
            time.sleep(2.0)
        return super().__getitems__(indices)


def run(ds, n_batches, step_s=0.0, **kw):
    dl = DataLoader(ds, batch_size=32, num_workers=8, **kw)
    waits, t0 = [], time.perf_counter()
    it = iter(dl)
    for _ in range(n_batches):
        t = time.perf_counter()
        next(it)
        waits.append(time.perf_counter() - t)
        time.sleep(step_s)  # stand-in for the GPU step
    el = time.perf_counter() - t0
    waits.sort()
    return n_batches * 32 / el, waits[int(0.99 * (len(waits) - 1))]


if __name__ == "__main__":
    print(f"torch {torch.__version__}")
    x, _ = run(SequentialDataset(32 * 24), 24)
    print(f"sequential __getitem__: {x:7.0f} samples/s")
    x, _ = run(RemoteDataset(32 * 400), 400)
    print(f"batched __getitems__:   {x:7.0f} samples/s")
    for in_order in (True, False):
        x, p99 = run(SlowTailDataset(32 * 400), 400, step_s=0.05, in_order=in_order)
        print(f"in_order={in_order!s:5}: {x:5.0f} samples/s, batch-wait p99 {p99:.2f} s")
