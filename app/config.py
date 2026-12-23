from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_tool(binary_name: str, suite_dir: str | None) -> str | None:
    """Resolve an EDA binary across OSS_CAD_SUITE, workspace tools dir, and PATH."""
    candidates: list[Path] = []
    if suite_dir:
        candidates.append(Path(suite_dir) / "bin" / binary_name)
        candidates.append(Path(suite_dir) / "bin" / f"{binary_name}.exe")

    default_suite = BASE_DIR.parent / "tools" / "oss-cad-suite"
    if default_suite.exists():
        candidates.append(default_suite / "bin" / binary_name)
        candidates.append(default_suite / "bin" / f"{binary_name}.exe")

    for cand in candidates:
        if cand.is_file():
            return str(cand)

    return shutil.which(binary_name)


@dataclass
class Settings:
    db_path: str = field(
        default_factory=lambda: os.getenv("WORKBENCH_DB_PATH", str(BASE_DIR / "data" / "workbench.db"))
    )
    kb_path: str = field(
        default_factory=lambda: os.getenv("WORKBENCH_KB_PATH", str(BASE_DIR / "kb" / "rtl_playbooks.json"))
    )
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "local").lower())
    azure_openai_endpoint: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_ENDPOINT", ""))
    azure_openai_api_key: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_API_KEY", ""))
    azure_openai_deployment: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_DEPLOYMENT", ""))
    azure_openai_api_version: str = field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
    )
    openai_compat_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_COMPAT_BASE_URL", "http://localhost:11434")
    )
    openai_compat_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_COMPAT_API_KEY", ""))
    openai_compat_model: str = field(default_factory=lambda: os.getenv("OPENAI_COMPAT_MODEL", "qwen2.5-coder:7b"))
    oss_cad_suite: str | None = field(default_factory=lambda: os.getenv("OSS_CAD_SUITE"))
    max_iters: int = field(default_factory=lambda: int(os.getenv("MAX_ITERS", "4")))
    tool_timeout_sec: int = field(default_factory=lambda: int(os.getenv("TOOL_TIMEOUT_SEC", "10")))
    max_workers: int = field(default_factory=lambda: int(os.getenv("MAX_WORKERS", "2")))
    iverilog_bin: str | None = field(init=False)
    vvp_bin: str | None = field(init=False)
    yosys_bin: str | None = field(init=False)

    def __post_init__(self) -> None:
        self.iverilog_bin = _resolve_tool("iverilog", self.oss_cad_suite)
        self.vvp_bin = _resolve_tool("vvp", self.oss_cad_suite)
        self.yosys_bin = _resolve_tool("yosys", self.oss_cad_suite)

    def tool_env(self) -> dict[str, str]:
        env = os.environ.copy()
        if self.iverilog_bin:
            bin_dir = Path(self.iverilog_bin).parent
            root_dir = bin_dir.parent
            lib_dir = root_dir / "lib"
            prepend = [str(bin_dir)]
            if lib_dir.exists():
                prepend.append(str(lib_dir))
                env.setdefault("YOSYS_LIB", str(lib_dir))
            env["PATH"] = os.pathsep.join(prepend + [env.get("PATH", "")])
        return env
