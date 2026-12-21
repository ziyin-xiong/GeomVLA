def fetch_visual_encoders(model_name):
    if model_name == "florence2":
        from .florence2 import load_florence2
        return load_florence2()
    raise ValueError(f"Unknown visual encoder: {model_name}")
