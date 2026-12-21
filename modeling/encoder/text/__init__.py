def fetch_text_encoders(model_name):
    """Return encoder class and latent dimension."""
    if model_name == 'florence2':
        return None, 1024
    raise ValueError(f"Unknown text encoder: {model_name}")


def fetch_tokenizers(model_name):
    """Return tokenizer class."""
    if model_name == 'florence2':
        from .florence2 import Florence2Tokenizer
        return Florence2Tokenizer()
    raise ValueError(f"Unknown tokenizer: {model_name}")
