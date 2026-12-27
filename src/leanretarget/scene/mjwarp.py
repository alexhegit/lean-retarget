"""LeanRetarget's MJWarp backend settings."""


def constraint_capacity(sim_backend: str, njmax: int | None = None) -> dict[str, int]:
    """Per-world constraint capacity for UniSim backend creation.

    The default lives in ``conf/stage/rl_train/simulator/mjwarp.yaml``; ``None`` keeps UniSim's own.
    """
    if sim_backend != "mjwarp" or njmax is None:
        return {}
    return {"mjwarp_njmax": njmax}
