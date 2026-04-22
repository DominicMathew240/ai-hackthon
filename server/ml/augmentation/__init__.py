from .noise import GaussianNoiseAugmenter


def create_augmenter(config: dict | None = None):
    config = config or {}
    noise_scale = config.get('noise_scale', float(config.get('noise_scale', 0.05)))
    seed = config.get('seed', None)
    return GaussianNoiseAugmenter(noise_scale=noise_scale, seed=seed)
