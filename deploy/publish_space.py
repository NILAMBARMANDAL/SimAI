"""Publish only the compiled public interface to a dedicated Hugging Face Space."""
import os
import re
import shutil
from pathlib import Path
from huggingface_hub import HfApi

folder = Path("frontend/dist")
space = os.environ["HF_SPACE_ID"]
if not re.fullmatch(r"[\w.-]+/[\w.-]+", space):
    raise SystemExit("Expected username/space-name")
if not os.environ.get("HF_TOKEN") or not (folder / "index.html").is_file():
    raise SystemExit("Missing token or web build")
shutil.copyfile("deploy/SPACE.md", folder / "README.md")
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(
    repo_id=space, repo_type="space", folder_path=str(folder),
    allow_patterns=["index.html", "README.md", "margaret.webp", "assets/*.js", "assets/*.css"],
    delete_patterns=["assets/*.js", "assets/*.css"],
    commit_message="Deploy SimAI " + os.environ.get("GITHUB_SHA", "")[:10],
)
