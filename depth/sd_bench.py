import time, torch
from sd_common import *
pipe = load(25)
c = embed(pipe, ["a photo of a cat"]); u = embed(pipe, [""])
for n in [1, 4, 8]:
    x = init_latents(range(n)); t = pipe.scheduler.timesteps[5]
    eps_cfg(pipe, x, t, c, u); torch.mps.synchronize()
    t0 = time.time()
    for _ in range(3):
        eps_cfg(pipe, x, t, c, u)
    torch.mps.synchronize()
    print(n, (time.time() - t0) / 3, "s per UNet call")
print("r range", r_of(pipe, pipe.scheduler.timesteps[0]), r_of(pipe, pipe.scheduler.timesteps[-1]))
