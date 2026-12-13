def build_backbone(name, device="cuda"):
    if name == "medsam":
        from .medsam import FrozenMedSAM

        return FrozenMedSAM(device=device)
    if name == "sam_med2d":
        from .sam_med2d import FrozenSAMMed2D

        return FrozenSAMMed2D(device=device)
    if name == "medsam2":
        from .medsam2 import FrozenMedSAM2

        return FrozenMedSAM2(device=device)
    raise ValueError(f"unknown backbone {name}")
