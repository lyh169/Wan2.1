from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="NSFW-API/NSFW_Wan_1.3b",
    local_dir="./models/NSFW_Wan_1.3b",
    resume_download=True,          # 关键：启用断点续传
    local_dir_use_symlinks=False,  # 如果你想直接放 local_dir 而非 cache
    max_workers=8,                 # 多线程加速（根据你的 CPU/网速调）
)
