# app.py - Wan2.1 T2V-1.3B FastAPI 服务（2026-03-05 修正版）
# 启动：uvicorn app:app --host 0.0.0.0 --port 8000

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.responses import FileResponse
import sys
import os
import hashlib
from datetime import datetime

# 添加 Wan2.1 项目根目录到 sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from wan import WanT2V
from wan.configs import WAN_CONFIGS
from wan.utils.utils import cache_video

app = FastAPI(title="Wan2.1 Text-to-Video API (T2V-1.3B)")

model = None

@app.on_event("startup")
async def startup_event():
    global model
    print("Loading Wan2.1 T2V-1.3B model...")
    try:
        cfg = WAN_CONFIGS['t2v-1.3B']
        model = WanT2V(
            config=cfg,
            checkpoint_dir="./models/Wan2.1-T2V-1.3B",  # ← 改成你的实际路径
            device_id=0,
            rank=0,
            t5_fsdp=False,
            dit_fsdp=False,
            use_usp=False,
        )
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Model loading failed: {e}")
        raise RuntimeError(f"Failed to load model: {e}")

class GenerateRequest(BaseModel):
    prompt: str
    size: str = "480*832"                  # 格式: "宽度*高度"
    frame_num: int = 81
    shift: float = 8.0
    sample_solver: str = "unipc"           # 推荐 unipc 更快
    sampling_steps: int = 50
    guide_scale: float = 6.5
    n_prompt: str = ""
    seed: int = -1


@app.post("/generate")
async def generate_video(req: GenerateRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    try:
        # 生成唯一文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prompt_hash = hashlib.md5(req.prompt.encode()).hexdigest()[:8]
        output_path = f"output_{timestamp}_{prompt_hash}.mp4"

        # 解析分辨率
        try:
            W, H = map(int, req.size.split("*"))
        except:
            raise ValueError("Invalid size format. Use 'WIDTH*HEIGHT' e.g. '480*832'")

        # 调用官方 generate 方法（参数名完全匹配签名）
        video_tensor = model.generate(
            input_prompt=req.prompt,           # 官方参数名：input_prompt
            size=(W, H),
            frame_num=req.frame_num,
            shift=req.shift,
            sample_solver=req.sample_solver,   # 支持 unipc 加速
            sampling_steps=req.sampling_steps,
            guide_scale=req.guide_scale,
            n_prompt=req.n_prompt,
            seed=req.seed,
            offload_model=True,
        )

        # 保存视频
        cache_video(
            tensor=video_tensor[None],
            save_file=output_path,
            fps=16,
            nrow=1,
            normalize=True,
            value_range=(-1, 1)
        )

        return {
            "status": "success",
            "video_path": output_path,
            "download_url": f"/download/{os.path.basename(output_path)}",
            "duration_seconds": f"{req.frame_num / 16.0:.1f}",
            "message": "视频生成完成"
        }

    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"生成失败: {str(e)}")


@app.get("/download/{filename}")
async def download_video(filename: str):
    file_path = filename
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="视频文件不存在")
    return FileResponse(file_path, media_type="video/mp4", filename=filename)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=6008)
