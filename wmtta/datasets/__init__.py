def get_samples(name, split="test"):
    """Yield (domain, image name, H x W x 3 uint8 image, {structure: mask}, box function)."""
    if name == "bkai":
        from .bkai import bkai_samples

        return bkai_samples(split)
    if name == "fundus":
        from .fundus import fundus_samples

        return fundus_samples(split)
    if name == "scgm":
        from .scgm import scgm_samples

        return scgm_samples("r1")
    raise ValueError(f"unknown dataset {name}")
