"""FuzeViz defaults: how a trajectory's endpoint (the final sample) is categorised, and how each category is drawn.

Every final sample x gets exactly one category, tested in this order:

    memorised     d1 / d2 < MEMO_RATIO, with d1, d2 the L2 distances from x to its nearest and 2nd-nearest training
                  image (the 1-NN / 2-NN ratio test common in the memorisation literature: a copy sits much closer
                  to one training image than to any other).
    interpolated  not memorised, and the KNN nearest training images are mixed: the most common class among them
                  makes up less than MIX_SHARE of the KNN. The sample sits between classes.
    novel         neither: a new sample inside one class's region.

Override per call with visualize(memo_ratio=, knn=, mix_share=) or the CLI flags --memo_ratio / --knn / --mix_share. Class is shown by colour only, and the
category by marker shape only.
"""

MEMO_RATIO = 1 / 3   # d(nearest) / d(2nd nearest) below this -> memorised
KNN = 10             # neighbours used for the class-mix test
MIX_SHARE = 0.7      # top-class share among the KNN below this -> interpolated (i.e. >= 4 of 10 from other classes)

CATEGORIES = ("memorised", "interpolated", "novel")
CATEGORY_MARKERS = {"memorised": "*", "interpolated": "D", "novel": "o"}
CATEGORY_SIZES = {"memorised": 110, "interpolated": 38, "novel": 40}   # matplotlib scatter area, equal visual weight

# ---------------------------------------------------------------------------- sampler (EDM, Karras et al. 2022)
SIGMA_MIN, SIGMA_MAX, RHO = 0.002, 80.0, 7.0
SIGMA_DATA = 0.5     # x_t panel shrink: x_t -> mu + (x_t - mu) / sqrt(1 + sigma^2 / SIGMA_DATA^2)

# ---------------------------------------------------------------------------- projection / plots
METHODS = ("pca", "means")   # default projections; "umap" needs umap-learn
FIT_PER_CLASS = 500          # training images per class used to fit the projection
N_SHOW = 64                  # trajectories drawn in paths / anim

# ---------------------------------------------------------------------------- storage (Modal Volume)
# Each can be overridden by the environment variable of the same name prefixed with FUZEVIZ_ (MODAL_PROFILE and
# MODAL_ENVIRONMENT are read under their usual names too). See storage.py.
VOLUME = "smoothop-outputs"           # Modal Volume holding trajectory files
MODAL_PROFILE = "sitan-chen-cs"       # Modal workspace profile that owns VOLUME
MODAL_ENVIRONMENT = "Diffusion-Creativity"
LOCAL_ROOT = "experiments"            # local dir (relative to the repo root) mirrored by the Volume's root
MOUNT = "/outputs"                    # where VOLUME is mounted inside a Modal container
