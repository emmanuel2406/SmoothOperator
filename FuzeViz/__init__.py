"""FuzeViz: record diffusion sampling trajectories and see, in 2-D, where each particle lands: on a memorised
training image, between classes, or somewhere new. See README.md for the usage guide.

Public API:
    TrajectoryRecorder   diffusers-compatible callback_on_step_end that records latents (and x0-predictions)
    sample_ode_cb        deterministic EDM / VE PF-ODE sampler (Euler / Heun) that drives a recorder
    edm_sigmas           the EDM noise schedule it uses
    record               sample N particles from a denoiser and return a trajectory dict
    visualize            trajectory dict + reference set -> plots, GIFs, summary.json
    compare              several configurations on the same seeds -> one GIF (colour = knob on a heat scale,
                         marker = second knob, grey baseline)
    analyse, categorise  the endpoint / commitment analysis behind visualize
    Projector            PCA / class-mean-plane / UMAP 2-D projection fitted on a reference set
    storage              save / load trajectory files on a Modal Volume (nothing kept locally)
    defaults             thresholds, marker shapes and storage settings
"""

from . import defaults, storage
from .project import Projector
from .record import record
from .recorder import TrajectoryRecorder, concat_states, edm_sigmas, sample_ode_cb
from .compare import compare
from .viz import analyse, categorise, visualize

__version__ = "0.1.0"
__all__ = ["TrajectoryRecorder", "sample_ode_cb", "edm_sigmas", "concat_states", "record", "visualize", "analyse",
           "categorise", "compare", "Projector", "storage", "defaults", "__version__"]
