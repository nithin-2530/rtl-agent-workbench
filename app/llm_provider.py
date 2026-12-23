from __future__ import annotations

import asyncio
import json
import re
from abc import ABC, abstractmethod
from typing import Any

import httpx
from pydantic import BaseModel, Field

from .config import Settings
from .eda_sandbox import SimResult, YosysResult


class AgentPatchProposal(BaseModel):
    diagnosis: str = Field(..., min_length=1)
    patch_strategy: str = Field(..., min_length=1)
    patched_rtl: str = Field(..., min_length=1)
    provider: str = "local"
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _build_system_prompt() -> str:
    return (
        "You are an RTL verification and debug assistant. "
        "Given buggy Verilog/SystemVerilog, compiler/simulation diagnostics, Yosys synthesis checks, "
        "and retrieved debug playbooks, return a strict JSON object with keys: "
        '"diagnosis", "patch_strategy", and "patched_rtl". '
        "Keep the module name and port list unchanged and make the minimal fix required."
    )


def _build_user_prompt(
    rtl_code: str,
    tb_code: str,
    sim: SimResult,
    yosys: YosysResult,
    playbooks: list[dict[str, Any]],
    iteration: int,
) -> str:
    pb_text = "\n".join(f"- [{p['id']}] {p['title']}: {p['guidance']}" for p in playbooks)
    return (
        f"Iteration: {iteration}\n"
        f"Simulator compiled={sim.compiled} passed={sim.passed}\n"
        f"Sim errors: {sim.errors}\n"
        f"Sim stdout tail:\n{sim.stdout[-1200:]}\n\n"
        f"Yosys ok={yosys.ok} passed={yosys.passed} latches={yosys.latch_count} "
        f"check_problems={yosys.check_problems}\n"
        f"Yosys warnings: {yosys.warnings}\n\n"
        f"Retrieved playbooks:\n{pb_text}\n\n"
        f"Current RTL:\n```systemverilog\n{rtl_code}\n```\n\n"
        f"Testbench:\n```systemverilog\n{tb_code}\n```"
    )


class LLMProvider(ABC):
    name: str

    @abstractmethod
    async def propose_patch(
        self,
        rtl_code: str,
        tb_code: str,
        sim: SimResult,
        yosys: YosysResult,
        playbooks: list[dict[str, Any]],
        iteration: int,
    ) -> AgentPatchProposal:
        raise NotImplementedError


class AzureOpenAIProvider(LLMProvider):
    """Calls Azure OpenAI Chat Completions with retry/backoff on transient status codes."""

    name = "azure_openai"
    RETRYABLE_STATUS = {429, 500, 502, 503, 504}

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        deployment: str,
        api_version: str = "2024-10-21",
        max_retries: int = 3,
        base_backoff_sec: float = 0.25,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.deployment = deployment
        self.api_version = api_version
        self.max_retries = max_retries
        self.base_backoff_sec = base_backoff_sec
        self._transport = transport

    def build_url(self) -> str:
        return (
            f"{self.endpoint}/openai/deployments/{self.deployment}"
            f"/chat/completions?api-version={self.api_version}"
        )

    async def propose_patch(
        self,
        rtl_code: str,
        tb_code: str,
        sim: SimResult,
        yosys: YosysResult,
        playbooks: list[dict[str, Any]],
        iteration: int,
    ) -> AgentPatchProposal:
        if not (self.endpoint and self.api_key and self.deployment):
            raise ValueError("Azure OpenAI endpoint, api_key, and deployment must be configured.")

        payload = {
            "messages": [
                {"role": "system", "content": _build_system_prompt()},
                {
                    "role": "user",
                    "content": _build_user_prompt(rtl_code, tb_code, sim, yosys, playbooks, iteration),
                },
            ],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "api-key": self.api_key,
            "Content-Type": "application/json",
        }
        url = self.build_url()

        last_err: Exception | None = None
        async with httpx.AsyncClient(timeout=30.0, transport=self._transport) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await client.post(url, json=payload, headers=headers)
                    if resp.status_code in self.RETRYABLE_STATUS and attempt < self.max_retries:
                        await asyncio.sleep(self.base_backoff_sec * (2**attempt))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    parsed = json.loads(content)
                    usage = data.get("usage") or {}
                    return AgentPatchProposal(
                        diagnosis=parsed["diagnosis"],
                        patch_strategy=parsed["patch_strategy"],
                        patched_rtl=parsed["patched_rtl"],
                        provider=self.name,
                        prompt_tokens=int(usage.get("prompt_tokens", 0)),
                        completion_tokens=int(usage.get("completion_tokens", 0)),
                    )
                except (httpx.HTTPError, KeyError, json.JSONDecodeError) as exc:
                    last_err = exc
                    if attempt < self.max_retries:
                        await asyncio.sleep(self.base_backoff_sec * (2**attempt))
                        continue
                    raise RuntimeError(f"Azure OpenAI request failed after retries: {exc}") from exc
        raise RuntimeError(f"Azure OpenAI request failed: {last_err}")


class OpenAICompatProvider(LLMProvider):
    """Calls any OpenAI-compatible /v1/chat/completions endpoint (vLLM, Ollama, OpenAI)."""

    name = "openai_compat"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._transport = transport

    async def propose_patch(
        self,
        rtl_code: str,
        tb_code: str,
        sim: SimResult,
        yosys: YosysResult,
        playbooks: list[dict[str, Any]],
        iteration: int,
    ) -> AgentPatchProposal:
        url = f"{self.base_url}/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _build_system_prompt()},
                {
                    "role": "user",
                    "content": _build_user_prompt(rtl_code, tb_code, sim, yosys, playbooks, iteration),
                },
            ],
        }
        async with httpx.AsyncClient(timeout=30.0, transport=self._transport) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            parsed = json.loads(data["choices"][0]["message"]["content"])
            usage = data.get("usage") or {}
            return AgentPatchProposal(
                diagnosis=parsed["diagnosis"],
                patch_strategy=parsed["patch_strategy"],
                patched_rtl=parsed["patched_rtl"],
                provider=self.name,
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
            )


class LocalRuleAgentProvider(LLMProvider):
    """Offline diagnostic-driven RTL repair agent guided by RAG and tool outputs."""

    name = "local"

    async def propose_patch(
        self,
        rtl_code: str,
        tb_code: str,
        sim: SimResult,
        yosys: YosysResult,
        playbooks: list[dict[str, Any]],
        iteration: int,
    ) -> AgentPatchProposal:
        lines = rtl_code.splitlines()
        diag_text = " ".join(sim.errors + yosys.warnings + [sim.stdout]).lower()

        # 1. Compile / syntax error: missing semicolon on preceding statement
        if not sim.compiled and ("syntax error" in diag_text or "unexpected" in diag_text):
            err_line = self._first_error_line(sim.errors)
            patched, changed, msg = self._fix_missing_semicolon(lines, err_line)
            if changed:
                return AgentPatchProposal(
                    diagnosis=f"Icarus Verilog syntax error near line {err_line}",
                    patch_strategy=msg,
                    patched_rtl="\n".join(patched) + "\n",
                    provider=self.name,
                )

        # 2. Yosys inferred latch in combinational always block
        if yosys.latch_count > 0 or "latch inferred" in diag_text:
            patched, changed, msg = self._fix_inferred_latch(rtl_code)
            if changed:
                return AgentPatchProposal(
                    diagnosis=f"Yosys reported {yosys.latch_count} inferred latch(es) in combinational logic",
                    patch_strategy=msg,
                    patched_rtl=patched,
                    provider=self.name,
                )

        # 3. Blocking assignment inside posedge clk sequential block
        patched, changed, msg = self._fix_blocking_in_seq(rtl_code)
        if changed:
            return AgentPatchProposal(
                diagnosis="Found blocking assignment (=) inside sequential always @(posedge clk) block",
                patch_strategy=msg,
                patched_rtl=patched,
                provider=self.name,
            )

        # 4. Counter / register missing reset branch
        if ("rst" in rtl_code and ("x" in diag_text or "reset" in diag_text or "mismatch" in diag_text)):
            patched, changed, msg = self._fix_missing_reset(rtl_code)
            if changed:
                return AgentPatchProposal(
                    diagnosis="Sequential register missing reset initialization branch",
                    patch_strategy=msg,
                    patched_rtl=patched,
                    provider=self.name,
                )

        # 5. Adder carry-out truncation (sum = a + b where sum is [W:0] or cout dropped)
        if "carry" in diag_text or "cout" in diag_text or "overflow" in diag_text or "sum" in diag_text:
            patched, changed, msg = self._fix_adder_width(rtl_code)
            if changed:
                return AgentPatchProposal(
                    diagnosis="Arithmetic assignment drops carry-out width during addition",
                    patch_strategy=msg,
                    patched_rtl=patched,
                    provider=self.name,
                )

        # 6. Rising-edge detector polarity (sig & prev -> sig & ~prev)
        patched, changed, msg = self._fix_edge_detector(rtl_code)
        if changed:
            return AgentPatchProposal(
                diagnosis="Rising-edge pulse expression checks delayed sample high instead of low",
                patch_strategy=msg,
                patched_rtl=patched,
                provider=self.name,
            )

        # 7. Inverted priority encoder (LSB checked before MSB)
        patched, changed, msg = self._fix_priority_encoder(rtl_code)
        if changed:
            return AgentPatchProposal(
                diagnosis="Priority encoder checks lower-index bits ahead of MSB",
                patch_strategy=msg,
                patched_rtl=patched,
                provider=self.name,
            )

        # 8. FIFO simultaneous read+write count update bug
        patched, changed, msg = self._fix_fifo_count(rtl_code)
        if changed:
            return AgentPatchProposal(
                diagnosis="FIFO count updates wr_en and rd_en independently instead of handling simultaneous 2'b11",
                patch_strategy=msg,
                patched_rtl=patched,
                provider=self.name,
            )

        # 9. AXI-Stream valid hold under !ready backpressure
        patched, changed, msg = self._fix_axis_valid_hold(rtl_code)
        if changed:
            return AgentPatchProposal(
                diagnosis="AXI-Stream output registers update unconditionally while m_valid && !m_ready",
                patch_strategy=msg,
                patched_rtl=patched,
                provider=self.name,
            )

        # 10. 101 sequence detector FSM transition bug
        patched, changed, msg = self._fix_fsm_seq101(rtl_code)
        if changed:
            return AgentPatchProposal(
                diagnosis="Sequence 101 FSM transitions out of S10/S1 incorrectly on overlapping input",
                patch_strategy=msg,
                patched_rtl=patched,
                provider=self.name,
            )

        pb_titles = ", ".join(p["id"] for p in playbooks[:2]) or "none"
        return AgentPatchProposal(
            diagnosis=f"No local rule matched diagnostics after checking playbooks ({pb_titles})",
            patch_strategy="Leave RTL unchanged; configure LLM_PROVIDER=azure_openai for open-ended edits",
            patched_rtl=rtl_code,
            provider=self.name,
        )

    @staticmethod
    def _first_error_line(errors: list[str]) -> int:
        for err in errors:
            m = re.search(r":(\d+):", err)
            if m:
                return int(m.group(1))
        return 1

    @staticmethod
    def _fix_missing_semicolon(lines: list[str], err_line: int) -> tuple[list[str], bool, str]:
        out = list(lines)
        for idx in (err_line - 2, err_line - 1):
            if 0 <= idx < len(out):
                stripped = out[idx].rstrip()
                code_only = stripped.split("//")[0].rstrip()
                if (
                    code_only
                    and not code_only.endswith((";", "begin", "end", ":", ",", "(", "{"))
                    and any(tok in code_only for tok in ("assign ", "<=", " = "))
                ):
                    if "//" in stripped:
                        head, comment = stripped.split("//", 1)
                        out[idx] = head.rstrip() + "; //" + comment
                    else:
                        out[idx] = stripped + ";"
                    return out, True, f"Inserted missing semicolon at line {idx + 1}"
        return out, False, ""

    @staticmethod
    def _fix_inferred_latch(rtl: str) -> tuple[str, bool, str]:
        # Handle case statement without default inside always @* / always_comb
        pat = re.compile(
            r"(always\s*(?:@\*|@\s*\(\s*\*\s*\)|_comb)\s*begin)(.*?)(endcase)",
            re.S,
        )
        m = pat.search(rtl)
        if m and "default:" not in m.group(2):
            lhs_m = re.search(r"(?:^|:)\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=", m.group(2), re.M)
            if lhs_m:
                lhs = lhs_m.group(1)
                default_line = f"            default: {lhs} = '0;\n        "
                fixed = rtl[: m.start(3)] + default_line + rtl[m.start(3) :]
                return fixed, True, f"Added default assignment for '{lhs}' inside case statement"
        # Handle if without else assigning a single signal in always @*
        if_pat = re.compile(r"(always\s*(?:@\*|@\s*\(\s*\*\s*\)|_comb)\s*begin\s*\n)(.*?)(\n\s*end)", re.S)
        m_if = if_pat.search(rtl)
        if m_if and "else" not in m_if.group(2):
            lhs_m = re.search(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=", m_if.group(2), re.M)
            if lhs_m:
                lhs = lhs_m.group(1)
                fixed = rtl[: m_if.end(1)] + f"        {lhs} = '0;\n" + rtl[m_if.end(1) :]
                return fixed, True, f"Initialized '{lhs}' to default value at top of always @* block"
        return rtl, False, ""

    @staticmethod
    def _fix_blocking_in_seq(rtl: str) -> tuple[str, bool, str]:
        # Rewrite blocking '=' to non-blocking '<=' only inside matched always @(posedge ...) blocks.
        lines = rtl.splitlines(keepends=True)
        out: list[str] = []
        in_seq = False
        depth = 0
        changed = False
        for line in lines:
            if not in_seq and re.search(r"\balways(?:_ff)?\s*@\s*\(\s*posedge\b", line):
                in_seq = True
                depth = len(re.findall(r"\bbegin\b", line)) - len(re.findall(r"\bend\b", line))
                out.append(line)
                continue
            if in_seq:
                code_part, sep, comment_part = line.partition("//")
                if not re.search(r"\b(?:if|else\s+if|for|while|localparam|parameter|integer)\b", code_part):
                    new_code = re.sub(r"(?<![<>=!])=(?!=)", "<=", code_part)
                    if new_code != code_part:
                        changed = True
                        code_part = new_code
                out.append(code_part + sep + comment_part)
                depth += len(re.findall(r"\bbegin\b", code_part)) - len(re.findall(r"\bend\b", code_part))
                if depth <= 0:
                    in_seq = False
            else:
                out.append(line)
        return "".join(out), changed, "Replaced blocking '=' with non-blocking '<=' inside posedge clk block"

    @staticmethod
    def _fix_missing_reset(rtl: str) -> tuple[str, bool, str]:
        if re.search(r"if\s*\(\s*!?rst", rtl):
            return rtl, False, ""
        pat = re.compile(
            r"(always(?:_ff)?\s*@\s*\(\s*posedge\s+clk[^)]*\)\s*begin\s*\n)(\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*<=\s*([^;]+);",
            re.M,
        )
        m = pat.search(rtl)
        if not m:
            return rtl, False, ""
        indent = m.group(2)
        reg_name = m.group(3)
        rhs = m.group(4)
        rst_cond = "!rst_n" if "rst_n" in rtl else "rst"
        replacement = (
            f"{m.group(1)}"
            f"{indent}if ({rst_cond}) begin\n"
            f"{indent}    {reg_name} <= '0;\n"
            f"{indent}end else begin\n"
            f"{indent}    {reg_name} <= {rhs};\n"
            f"{indent}end"
        )
        fixed = rtl[: m.start()] + replacement + rtl[m.end() :]
        return fixed, True, f"Added reset guard '{rst_cond}' initializing '{reg_name}' to zero"

    @staticmethod
    def _fix_adder_width(rtl: str) -> tuple[str, bool, str]:
        # Case A: assign {cout, sum} = a + b; missing extension? Actually handles assign sum = a + b;
        m = re.search(r"assign\s+sum\s*=\s*\(?a\s*\+\s*b\)?\s*;", rtl)
        if m and re.search(r"output\s+(?:logic|wire)\s*\[\s*\d+\s*:\s*0\s*\]\s*sum", rtl):
            fixed = rtl[: m.start()] + "assign sum = {1'b0, a} + {1'b0, b};" + rtl[m.end() :]
            return fixed, True, "Zero-extended operands to preserve carry-out bit in sum"
        # Case B: wrong width truncation using sum = (a + b) & 4'hF;
        m2 = re.search(r"assign\s+sum\s*=\s*\(\s*a\s*\+\s*b\s*\)\s*&\s*[^;]+;", rtl)
        if m2:
            fixed = rtl[: m2.start()] + "assign sum = {1'b0, a} + {1'b0, b};" + rtl[m2.end() :]
            return fixed, True, "Removed output bitmask truncation and preserved carry-out"
        # Case C: assign cout = 1'b0; with assign sum = a + b;
        if re.search(r"assign\s+cout\s*=\s*1'b0\s*;", rtl) and re.search(r"assign\s+sum\s*=\s*a\s*\+\s*b\s*;", rtl):
            fixed = re.sub(r"assign\s+cout\s*=\s*1'b0\s*;\s*\n\s*assign\s+sum\s*=\s*a\s*\+\s*b\s*;", "assign {cout, sum} = {1'b0, a} + {1'b0, b};", rtl)
            if fixed != rtl:
                return fixed, True, "Computed {cout, sum} together using zero-extended addition"
        return rtl, False, ""

    @staticmethod
    def _fix_edge_detector(rtl: str) -> tuple[str, bool, str]:
        m = re.search(r"assign\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*&\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*;", rtl)
        if m:
            out_sig, cur_sig, prev_sig = m.group(1), m.group(2), m.group(3)
            if "prev" in prev_sig or prev_sig.endswith(("_d", "_q")):
                fixed = rtl[: m.start()] + f"assign {out_sig} = {cur_sig} & ~{prev_sig};" + rtl[m.end() :]
                return fixed, True, f"Inverted delayed sample in rising-edge expression: {cur_sig} & ~{prev_sig}"
        return rtl, False, ""

    @staticmethod
    def _fix_priority_encoder(rtl: str) -> tuple[str, bool, str]:
        # Detect inverted LSB-first if-chain req[0] -> req[1] -> req[2] -> req[3]
        pat = re.compile(
            r"if\s*\(\s*req\[0\]\s*\)\s*begin\s*idx\s*=\s*2'd0;\s*valid\s*=\s*1'b1;\s*end\s*"
            r"else\s+if\s*\(\s*req\[1\]\s*\)\s*begin\s*idx\s*=\s*2'd1;\s*valid\s*=\s*1'b1;\s*end\s*"
            r"else\s+if\s*\(\s*req\[2\]\s*\)\s*begin\s*idx\s*=\s*2'd2;\s*valid\s*=\s*1'b1;\s*end\s*"
            r"else\s+if\s*\(\s*req\[3\]\s*\)\s*begin\s*idx\s*=\s*2'd3;\s*valid\s*=\s*1'b1;\s*end",
            re.S,
        )
        m = pat.search(rtl)
        if m:
            repl = (
                "if (req[3]) begin idx = 2'd3; valid = 1'b1; end\n"
                "        else if (req[2]) begin idx = 2'd2; valid = 1'b1; end\n"
                "        else if (req[1]) begin idx = 2'd1; valid = 1'b1; end\n"
                "        else if (req[0]) begin idx = 2'd0; valid = 1'b1; end"
            )
            return rtl[: m.start()] + repl + rtl[m.end() :], True, "Reordered priority encoder checks from MSB req[3] down to req[0]"
        return rtl, False, ""

    @staticmethod
    def _fix_fifo_count(rtl: str) -> tuple[str, bool, str]:
        pat = re.compile(
            r"if\s*\(\s*do_wr\s*\)\s*count\s*<=\s*count\s*\+\s*1'b1;\s*\n\s*"
            r"else\s+if\s*\(\s*do_rd\s*\)\s*count\s*<=\s*count\s*-\s*1'b1;",
            re.M,
        )
        m = pat.search(rtl)
        if m:
            repl = (
                "case ({do_wr, do_rd})\n"
                "                2'b10: count <= count + 1'b1;\n"
                "                2'b01: count <= count - 1'b1;\n"
                "                default: count <= count;\n"
                "            endcase"
            )
            return rtl[: m.start()] + repl + rtl[m.end() :], True, "Handled simultaneous {do_wr, do_rd} == 2'b11 explicitly in FIFO count update"
        return rtl, False, ""

    @staticmethod
    def _fix_axis_valid_hold(rtl: str) -> tuple[str, bool, str]:
        pat = re.compile(
            r"(else\s+begin\s*\n\s*)(m_valid\s*<=\s*s_valid;\s*\n\s*if\s*\(\s*s_valid\s*\)\s*m_data\s*<=\s*s_data;)",
            re.M,
        )
        m = pat.search(rtl)
        if m and "!m_valid || m_ready" not in rtl:
            repl = (
                f"{m.group(1)}if (!m_valid || m_ready) begin\n"
                "                m_valid <= s_valid;\n"
                "                if (s_valid) m_data <= s_data;\n"
                "            end"
            )
            return rtl[: m.start()] + repl + rtl[m.end() :], True, "Gated m_valid/m_data updates with (!m_valid || m_ready) to preserve TVALID under stall"
        return rtl, False, ""

    @staticmethod
    def _fix_fsm_seq101(rtl: str) -> tuple[str, bool, str]:
        pat = re.compile(
            r"(S10\s*:\s*begin\s*\n\s*if\s*\(\s*din\s*\)\s*begin\s*\n\s*detected\s*=\s*1'b1;\s*\n\s*next_state\s*=\s*)S0(\s*;)",
            re.M,
        )
        m = pat.search(rtl)
        if m:
            return (
                rtl[: m.start()] + m.group(1) + "S1" + m.group(2) + rtl[m.end() :],
                True,
                "Transitioned S10 on din=1 to S1 instead of S0 to catch overlapping 101 sequences",
            )
        return rtl, False, ""


def create_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "azure_openai":
        return AzureOpenAIProvider(
            endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            deployment=settings.azure_openai_deployment,
            api_version=settings.azure_openai_api_version,
        )
    if settings.llm_provider == "openai_compat":
        return OpenAICompatProvider(
            base_url=settings.openai_compat_base_url,
            api_key=settings.openai_compat_api_key,
            model=settings.openai_compat_model,
        )
    return LocalRuleAgentProvider()
