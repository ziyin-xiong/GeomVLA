def fetch_model_class(model_type):
    if model_type == 'geomvla_action_denoiser':
        from .geomvla_action_denoiser import GeomVLAActionDenoiser
        return GeomVLAActionDenoiser
    if model_type == 'geomvla_joint_denoiser':
        from .geomvla_joint_denoiser import GeomVLAJointDenoiser
        return GeomVLAJointDenoiser
    return None
