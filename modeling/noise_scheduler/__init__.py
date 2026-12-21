from .rectified_flow import RFScheduler


def fetch_schedulers(denoise_model, denoise_timesteps):
    if denoise_model != "rectified_flow":
        raise ValueError(f"Unsupported denoise_model: {denoise_model!r}")

    noise_sampler_config = {"mean": 0, "std": 1.5}
    position_noise_scheduler = RFScheduler(noise_sampler_config=noise_sampler_config)
    rotation_noise_scheduler = RFScheduler(noise_sampler_config=noise_sampler_config)
    return position_noise_scheduler, rotation_noise_scheduler
