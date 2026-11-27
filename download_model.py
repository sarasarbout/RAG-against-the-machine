
from huggingface_hub import snapshot_download

model_id = "Qwen/Qwen3-0.6B"

snapshot_download(
    repo_id=model_id
)

print("Model downloaded successfully!")

