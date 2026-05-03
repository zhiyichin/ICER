import os
import dotenv

from pathlib import Path


def hf_hub_token():
    """Token for gated Hugging Face models (reads env set by shell or `.env`)."""
    return os.getenv("HUGGINGFACE_HUB_TOKEN") or os.getenv("HF_TOKEN")


def setup_hf_cache(root_cache_dir=None):
    dotenv.load_dotenv()
    os.environ["HF_CACHE_DIR"] = os.getenv("HF_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    if root_cache_dir is None:
        root_cache_dir = os.environ.get("HF_CACHE_DIR")

    hf_home = Path(root_cache_dir)
    for sub in ["", "hub", "transformers", "datasets"]:
        (hf_home / sub).mkdir(parents=True, exist_ok=True)

    for var in [
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "HF_DATASETS_CACHE",
        "HF_HUB_DISABLE_TELEMETRY",
    ]:
        os.environ.pop(var, None)

    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_CACHE"] = str(hf_home / "hub")
    os.environ["HUGGINGFACE_HUB_CACHE"] = os.environ["HF_HUB_CACHE"]
    os.environ["TRANSFORMERS_CACHE"] = str(hf_home / "transformers")
    os.environ["HF_DATASETS_CACHE"] = str(hf_home / "datasets")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    tok = hf_hub_token()
    if tok:
        os.environ["HUGGINGFACE_HUB_TOKEN"] = tok
        os.environ["HF_TOKEN"] = tok

    return hf_home

if __name__ == "__main__":
    print(setup_hf_cache())
