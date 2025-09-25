import os
from typing import List
from typing import Optional

from huggingface_hub import snapshot_download  # pyright: ignore[reportMissingImports]
from huggingface_hub.errors import HfHubHTTPError  # pyright: ignore[reportMissingImports]


def _get_hf_token() -> Optional[str]:
    token = (
        os.getenv("HUGGINGFACEHUB_API_TOKEN")
        or os.getenv("HF_TOKEN")
        or os.getenv("HF_AUTH_TOKEN")
    )
    return token


def download_models(model_ids: List[str], target_dir: str) -> None:
    os.makedirs(target_dir, exist_ok=True)

    token = _get_hf_token()

    for model_id in model_ids:
        model_dir = os.path.join(target_dir, model_id.replace("/", "_"))
        try:
            snapshot_download(
                repo_id=model_id,
                local_dir=model_dir,
                local_dir_use_symlinks=False,
                resume_download=True,
                max_workers=8,
                token=token,
            )
            print(f"[OK] 已下载: {model_id} -> {model_dir}")
        except HfHubHTTPError as e:
            status = getattr(e.response, "status_code", None)
            if status in {401, 403}:
                print(
                    f"[跳过] {model_id}: 认证/权限错误({status}). 请设置有效的HF_TOKEN并确认已接受模型协议。"
                )
            else:
                print(f"[失败] {model_id}: {repr(e)}")
        except Exception as e:  # 网络超时/其他
            print(f"[失败] {model_id}: {repr(e)}")


if __name__ == "__main__":
    default_models = [
        "BAAI/bge-m3",
        "BAAI/bge-reranker-large",
        "Qwen/Qwen2.5-14B-Instruct"
    ]
    base_dir = os.path.join(os.path.dirname(__file__), "models")
    download_models(default_models, base_dir)


