# -*- coding: utf-8 -*-
"""剪映官方 MCP 的单连接 STDIO JSON-RPC 2.0 保活传输层与内存 Mock 传输层。

纯 Python 标准库实现，零第三方依赖。
"""

from __future__ import annotations

import abc
import copy
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable

try:  # 作为包导入
    from . import policy
except ImportError:  # 作为脚本/平铺目录导入
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import policy  # type: ignore

TransportError = policy.TransportError
PolicyViolationError = policy.PolicyViolationError


__all__ = [
    "MCP_PROTOCOL_VERSION",
    "DEFAULT_REQUEST_TIMEOUT",
    "DEFAULT_SHUTDOWN_TIMEOUT",
    "McpTransport",
    "parse_mcp_tool_result",
    "StdioMcpTransport",
    "InMemoryMockTransport",
]

MCP_PROTOCOL_VERSION = "2025-11-25"
DEFAULT_REQUEST_TIMEOUT = 60.0
DEFAULT_SHUTDOWN_TIMEOUT = 5.0


# ---------------------------------------------------------------------------
# 辅助解析函数
# ---------------------------------------------------------------------------


def parse_mcp_tool_result(rpc_result: dict[str, Any]) -> dict[str, Any]:
    """将官方 MCP tools/call 的结果标准化为普通字典。"""
    if not isinstance(rpc_result, dict):
        return {"text": "", "content": [], "isError": False, "raw": rpc_result}

    is_error = bool(rpc_result.get("isError", False))
    structured = rpc_result.get("structuredContent")
    if isinstance(structured, dict):
        result = copy.deepcopy(structured)
        result["isError"] = is_error
        result["raw"] = rpc_result
        return result

    content = rpc_result.get("content")
    content_list = content if isinstance(content, list) else []
    first_text: str | None = None
    for item in content_list:
        if isinstance(item, dict) and item.get("type") == "text":
            text_val = item.get("text")
            if isinstance(text_val, str):
                first_text = text_val
                break

    if first_text is not None:
        try:
            parsed = json.loads(first_text)
        except (ValueError, TypeError):
            parsed = None
        if isinstance(parsed, dict):
            result = copy.deepcopy(parsed)
            result["isError"] = is_error
            result["raw"] = rpc_result
            return result

    return {
        "text": first_text,
        "content": copy.deepcopy(content_list),
        "isError": is_error,
        "raw": rpc_result,
    }


# ---------------------------------------------------------------------------
# 抽象基类
# ---------------------------------------------------------------------------


class McpTransport(abc.ABC):
    """MCP 传输层抽象基类。"""

    @property
    @abc.abstractmethod
    def is_connected(self) -> bool:
        """当前是否处于已连接状态。"""

    @property
    def is_broken(self) -> bool:
        """连接是否曾异常中断（需显式 connect/close 复位，严禁静默自动重启）。"""
        return False

    @property
    @abc.abstractmethod
    def connection_id(self) -> str | None:
        """当前连接标识，未连接时为 None。"""

    @property
    @abc.abstractmethod
    def server_info(self) -> dict[str, Any]:
        """服务端 serverInfo 信息。"""

    @property
    @abc.abstractmethod
    def connect_count(self) -> int:
        """累计成功建立连接次数。"""

    @property
    @abc.abstractmethod
    def call_count(self) -> int:
        """累计成功发出（或尝试发出）的工具调用次数。"""

    @abc.abstractmethod
    def connect(self) -> dict[str, Any]:
        """建立（或复用）长连接并返回 server_info。"""

    @abc.abstractmethod
    def list_tools(self) -> list[dict[str, Any]]:
        """获取服务端工具清单。"""

    @abc.abstractmethod
    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """调用工具并返回标准化字典。"""

    @abc.abstractmethod
    def close(self) -> None:
        """关闭连接（幂等）。"""

    def ensure_connected(self) -> dict[str, Any]:
        """显式确保连接存在（已连接时复用，不重开）。"""
        return self.connect()

    def __enter__(self) -> "McpTransport":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# STDIO JSON-RPC 2.0 传输层
# ---------------------------------------------------------------------------


class StdioMcpTransport(McpTransport):
    """基于官方 @capcut/jianying-mcp 的单连接 STDIO JSON-RPC 2.0 传输层。"""

    def __init__(
        self,
        repo_root: str | Path | None = None,
        node_executable: str = "node",
        client_name: str = "capcut-skill-adapter",
        client_version: str = "1.0.0",
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        verify_package: bool = True,
        extra_env: dict[str, str] | None = None,
        popen_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.repo_root = repo_root
        self.node_executable = node_executable
        self.client_name = client_name
        self.client_version = client_version
        self.request_timeout = float(request_timeout)
        self.verify_package = verify_package
        self.extra_env = dict(extra_env) if extra_env else {}
        self._popen_factory = popen_factory

        self._lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, dict[str, Any]] = {}
        self._next_id = 1

        self._proc: Any = None
        self._connected = False
        self._connection_id: str | None = None
        self._server_info: dict[str, Any] = {}
        self._connect_count = 0
        self._call_count = 0

        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_tail: deque[bytes] = deque(maxlen=64)
        self._stderr_tail_lock = threading.Lock()
        self._broken_reason: str | None = None

    # -- 属性 --------------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_broken(self) -> bool:
        return self._broken_reason is not None

    @property
    def connection_id(self) -> str | None:
        return self._connection_id

    @property
    def server_info(self) -> dict[str, Any]:
        return copy.deepcopy(self._server_info)

    @property
    def connect_count(self) -> int:
        return self._connect_count

    @property
    def call_count(self) -> int:
        return self._call_count

    # -- 内部辅助 ----------------------------------------------------------

    def _stderr_tail_text(self) -> str:
        with self._stderr_tail_lock:
            raw = b"".join(self._stderr_tail)
        text = raw.decode("utf-8", errors="replace").strip()
        if len(text) > 2000:
            text = text[-2000:]
        return text

    def _broken_message(self, reason: str) -> str:
        tail = self._stderr_tail_text()
        hint = (
            "长连接已断开，严禁静默自动重启子进程；"
            "已持有的 cardId 已失效（stale_interaction），请重新发起会话。"
        )
        parts = [f"剪映 MCP 传输失败：{reason}", hint]
        if tail:
            parts.append(f"stderr 尾部：\n{tail}")
        return "\n".join(parts)

    def _mark_broken(
        self, reason: str, *, connection_id: str | None = None
    ) -> TransportError:
        with self._lock:
            if connection_id is not None and self._connection_id != connection_id:
                return TransportError(self._broken_message(reason))
            self._connected = False
            if self._broken_reason is None:
                self._broken_reason = reason
        err = TransportError(self._broken_message(reason))
        self._fail_all_pending(err)
        return err

    def _fail_all_pending(self, exc: Exception) -> None:
        with self._pending_lock:
            entries = list(self._pending.values())
            self._pending.clear()
        for entry in entries:
            if entry["exception"] is None:
                entry["exception"] = exc
            entry["event"].set()

    def _drain_stderr(self, stream: Any) -> None:
        try:
            while True:
                chunk = stream.read(1024)
                if not chunk:
                    break
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8", errors="replace")
                with self._stderr_tail_lock:
                    self._stderr_tail.append(chunk)
        except Exception:
            pass

    def _read_jsonrpc_frames(self, stream: Any) -> None:
        """读取 NDJSON 或 Content-Length 帧，返回 (payload_bytes) 的迭代器。"""
        buf = bytearray()

        def fill() -> bool:
            chunk = stream.read(4096)
            if not chunk:
                return False
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8", errors="replace")
            buf.extend(chunk)
            return True

        def read_line_bytes() -> bytes | None:
            while True:
                idx = buf.find(b"\n")
                if idx >= 0:
                    line = bytes(buf[: idx + 1])
                    del buf[: idx + 1]
                    return line
                if not fill():
                    if buf:
                        line = bytes(buf)
                        buf.clear()
                        return line
                    return None

        def read_exact(n: int) -> bytes | None:
            while len(buf) < n:
                if not fill():
                    return None
            data = bytes(buf[:n])
            del buf[:n]
            return data

        while True:
            line = read_line_bytes()
            if line is None:
                return
            stripped = line.strip()
            if not stripped:
                continue
            lower = stripped.lower()
            if lower.startswith(b"content-length:"):
                try:
                    length = int(stripped.split(b":", 1)[1].strip())
                    if length < 0:
                        raise ValueError("negative content-length")
                except (ValueError, IndexError) as exc:
                    raise TransportError(
                        f"非法 Content-Length 帧头，连接已失步：{stripped!r}"
                    ) from exc
                # 读取剩余头部直到空行
                while True:
                    hdr = read_line_bytes()
                    if hdr is None:
                        return
                    if not hdr.strip():
                        break
                payload = read_exact(length)
                if payload is None:
                    return
                yield payload
            else:
                yield stripped

    def _stdout_reader(self, stream: Any, connection_id: str) -> None:
        try:
            for payload in self._read_jsonrpc_frames(stream):
                if self._connection_id != connection_id:
                    # 旧连接的残留线程，直接退出
                    return
                try:
                    message = json.loads(payload.decode("utf-8", errors="replace"))
                except (ValueError, TypeError):
                    continue
                if not isinstance(message, dict):
                    continue
                self._handle_incoming(message)
            # EOF：仅当仍属于当前连接且仍标记连接中才视为断链
            if self._connection_id == connection_id and self._connected:
                self._mark_broken(
                    "服务端 stdout 已到达 EOF，子进程连接中断",
                    connection_id=connection_id,
                )
        except Exception as exc:  # pragma: no cover - 防御性
            if self._connection_id == connection_id and self._connected:
                self._mark_broken(
                    f"读取子进程输出异常：{exc}",
                    connection_id=connection_id,
                )

    def _handle_incoming(self, message: dict[str, Any]) -> None:
        # JSON-RPC 2.0：凡是含 method 字段的都是服务端发来的通知或请求，绝不是本地响应
        if "method" in message:
            if "id" in message and message.get("id") is not None:
                try:
                    self._send_message(
                        {
                            "jsonrpc": "2.0",
                            "id": message.get("id"),
                            "error": {
                                "code": -32601,
                                "message": f"Client does not support server request: {message.get('method')}",
                            },
                        }
                    )
                except Exception:
                    pass
            return
        msg_id = message.get("id")
        if msg_id is None:
            return
        with self._pending_lock:
            entry = self._pending.pop(msg_id, None)
        if entry is None:
            return
        if "error" in message and message["error"] is not None:
            err_obj = message["error"]
            if isinstance(err_obj, dict):
                code = err_obj.get("code")
                msg = err_obj.get("message", "")
                entry["exception"] = TransportError(
                    f"JSON-RPC 错误（id={msg_id}, code={code}）：{msg}"
                )
            else:
                entry["exception"] = TransportError(
                    f"JSON-RPC 错误（id={msg_id}）：{err_obj!r}"
                )
        else:
            entry["result"] = message.get("result")
        entry["event"].set()

    def _send_message(self, message: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise TransportError("剪映 MCP 子进程未启动或 stdin 不可用")
        data = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            with self._write_lock:
                proc.stdin.write(data)
                proc.stdin.flush()
        except Exception as exc:
            raise self._mark_broken(f"写入子进程 stdin 失败：{exc}") from exc

    def _request(
        self,
        method: str,
        params: dict[str, Any],
        timeout: float | None = None,
    ) -> Any:
        proc = self._proc
        if not self._connected or proc is None:
            if self._broken_reason is not None:
                raise TransportError(self._broken_message(self._broken_reason))
            raise TransportError("剪映 MCP 未连接，请先调用 connect()")
        if proc.poll() is not None:
            raise self._mark_broken(
                f"子进程在请求前已退出（returncode={proc.poll()}）"
            )

        effective_timeout = self.request_timeout if timeout is None else float(timeout)
        with self._pending_lock:
            req_id = self._next_id
            self._next_id += 1
            entry: dict[str, Any] = {
                "event": threading.Event(),
                "result": None,
                "exception": None,
            }
            self._pending[req_id] = entry

        message = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params,
        }
        try:
            self._send_message(message)
        except Exception:
            with self._pending_lock:
                self._pending.pop(req_id, None)
            raise

        deadline = time.monotonic() + max(0.0, effective_timeout)
        try:
            while True:
                if entry["event"].is_set():
                    if entry["exception"] is not None:
                        raise entry["exception"]
                    return entry["result"]
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if entry["event"].is_set():
                        if entry["exception"] is not None:
                            raise entry["exception"]
                        return entry["result"]
                    if entry["exception"] is not None:
                        raise entry["exception"]
                    raise TransportError(
                        f"剪映 MCP 请求超时（method={method}, timeout={effective_timeout}s）"
                    )
                signaled = entry["event"].wait(min(remaining, 0.2))
                if signaled:
                    if entry["exception"] is not None:
                        raise entry["exception"]
                    return entry["result"]
                if proc.poll() is not None:
                    raise self._mark_broken(
                        f"子进程在等待响应期间退出（returncode={proc.poll()}）"
                    )
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

    def _terminate_process(self, proc: Any) -> None:
        if proc is None:
            return
        try:
            if proc.stdin is not None and not getattr(proc.stdin, "closed", False):
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            try:
                proc.wait(timeout=DEFAULT_SHUTDOWN_TIMEOUT)
                return
            except subprocess.TimeoutExpired:
                pass
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=DEFAULT_SHUTDOWN_TIMEOUT)
                return
            except Exception:
                pass
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
        except Exception:
            pass

    def _detach_state_locked(
        self,
    ) -> tuple[Any, list[threading.Thread | None]]:
        """在持有 _lock 时原子清空连接状态并取出待清理句柄（供锁外清理，避免与读线程死锁）。"""
        proc = self._proc
        threads = [self._stdout_thread, self._stderr_thread]
        self._proc = None
        self._connected = False
        self._connection_id = None
        self._broken_reason = None
        self._stdout_thread = None
        self._stderr_thread = None
        return proc, threads

    def _finish_cleanup(
        self, proc: Any, threads: list[threading.Thread | None]
    ) -> None:
        self._terminate_process(proc)
        for thread in threads:
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=DEFAULT_SHUTDOWN_TIMEOUT)

    def _cleanup_current(self, proc: Any) -> None:
        with self._lock:
            current_proc, threads = self._detach_state_locked()
            target_proc = current_proc if current_proc is not None else proc
        self._finish_cleanup(target_proc, threads)

    # -- 公开接口 ----------------------------------------------------------

    def connect(self) -> dict[str, Any]:
        with self._lock:
            existing = self._proc
            if self._connected and existing is not None:
                if existing.poll() is None:
                    # 单连接保活：复用现有连接，绝不重开子进程
                    return copy.deepcopy(self._server_info)
                # 已连接状态下子进程意外退出：严禁静默重启
                err = self._mark_broken(
                    f"子进程已意外退出（returncode={existing.poll()}）"
                )
                raise err

            # 清理可能残留的旧进程，准备建立全新会话
            if existing is not None:
                self._cleanup_current(existing)

            if self.verify_package:
                verified = policy.verify_locked_mcp_package(self.repo_root)
                entrypoint_path = verified["entrypoint_path"]
            else:
                root = (
                    Path(self.repo_root).resolve()
                    if self.repo_root is not None
                    else Path(__file__).resolve().parents[2]
                )
                entrypoint_path = str(
                    root
                    / "node_modules"
                    / "@capcut"
                    / "jianying-mcp"
                    / "bin"
                    / "jianying-mcp.cjs"
                )

            if self._popen_factory is None:
                if not Path(entrypoint_path).is_file():
                    raise TransportError(
                        f"未找到官方 MCP 入口文件：{entrypoint_path}，"
                        "请先安装锁定版本 @capcut/jianying-mcp@0.8.118"
                    )
                cmd = [self.node_executable, entrypoint_path]
                env = os.environ.copy()
                env.update(self.extra_env)
                creationflags = 0
                if os.name == "nt":
                    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                    env=env,
                    creationflags=creationflags,
                    shell=False,
                )
            else:
                cmd = [self.node_executable, entrypoint_path]
                env = os.environ.copy()
                env.update(self.extra_env)
                creationflags = 0
                if os.name == "nt":
                    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                proc = self._popen_factory(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                    env=env,
                    creationflags=creationflags,
                    shell=False,
                )

            connection_id = f"stdio-{uuid.uuid4().hex[:12]}"
            self._proc = proc
            self._connection_id = connection_id
            self._connected = True
            self._broken_reason = None
            self._server_info = {}
            with self._pending_lock:
                self._pending.clear()
            with self._stderr_tail_lock:
                self._stderr_tail.clear()

            self._stdout_thread = threading.Thread(
                target=self._stdout_reader,
                args=(proc.stdout, connection_id),
                name=f"mcp-stdout-{connection_id}",
                daemon=True,
            )
            if proc.stderr is not None:
                self._stderr_thread = threading.Thread(
                    target=self._drain_stderr,
                    args=(proc.stderr,),
                    name=f"mcp-stderr-{connection_id}",
                    daemon=True,
                )
                self._stderr_thread.start()
            self._stdout_thread.start()

            try:
                init_result = self._request(
                    "initialize",
                    {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": {
                            "name": self.client_name,
                            "version": self.client_version,
                        },
                    },
                    timeout=self.request_timeout,
                )
                if not isinstance(init_result, dict):
                    raise TransportError(
                        f"initialize 响应格式异常：{init_result!r}"
                    )
                server_info = init_result.get("serverInfo")
                if not isinstance(server_info, dict):
                    raise TransportError(
                        f"initialize 响应缺少 serverInfo：{init_result!r}"
                    )
                version = server_info.get("version")
                if version != policy.LOCKED_MCP_VERSION:
                    self._cleanup_current(proc)
                    raise policy.PolicyViolationError(
                        f"剪映 MCP 服务端版本必须为 {policy.LOCKED_MCP_VERSION!r}，"
                        f"当前为 {version!r}"
                    )
                self._send_message(
                    {
                        "jsonrpc": "2.0",
                        "method": "notifications/initialized",
                        "params": {},
                    }
                )
            except Exception:
                if self._proc is proc:
                    self._cleanup_current(proc)
                raise

            self._server_info = copy.deepcopy(server_info)
            self._connect_count += 1
            return copy.deepcopy(self._server_info)

    def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            params: dict[str, Any] = {}
            if cursor is not None:
                params["cursor"] = cursor
            result = self._request("tools/list", params, timeout=self.request_timeout)
            if not isinstance(result, dict):
                raise TransportError(f"tools/list 响应格式异常：{result!r}")
            page = result.get("tools")
            if isinstance(page, list):
                tools.extend(copy.deepcopy(page))
            next_cursor = result.get("nextCursor")
            if isinstance(next_cursor, str) and next_cursor and next_cursor != cursor:
                cursor = next_cursor
                continue
            break
        return tools

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        # 传输层兜底防线：先做策略校验与参数标准化
        safe_args = policy.sanitize_and_validate_arguments(tool_name, arguments)
        self._call_count += 1
        result = self._request(
            "tools/call",
            {"name": tool_name, "arguments": safe_args},
            timeout=timeout if timeout is not None else self.request_timeout,
        )
        if not isinstance(result, dict):
            raise TransportError(f"tools/call 响应格式异常：{result!r}")
        return parse_mcp_tool_result(result)

    def close(self) -> None:
        with self._lock:
            if (
                self._proc is None
                and not self._connected
                and self._connection_id is None
                and self._broken_reason is None
            ):
                return
            proc, threads = self._detach_state_locked()
        self._fail_all_pending(TransportError("剪映 MCP 连接已关闭"))
        self._finish_cleanup(proc, threads)


# ---------------------------------------------------------------------------
# 纯内存 Mock 传输层
# ---------------------------------------------------------------------------


class InMemoryMockTransport(McpTransport):
    """纯内存 Mock 传输层，供单元测试使用（绝不启动子进程）。"""

    def __init__(
        self,
        *,
        auto_connect: bool = False,
        server_info: dict[str, Any] | None = None,
        tools_catalog: list[dict[str, Any]] | None = None,
    ) -> None:
        self._auto_connect = auto_connect
        default_server = {
            "name": "jianying-hub-mcp",
            "version": policy.LOCKED_MCP_VERSION,
        }
        if isinstance(server_info, dict):
            default_server.update(copy.deepcopy(server_info))
        self._server_info: dict[str, Any] = default_server
        self._tools_catalog: list[dict[str, Any]] = (
            copy.deepcopy(tools_catalog) if tools_catalog is not None else []
        )

        self._handlers: dict[str, Any] = {}
        self._queues: dict[str, deque[Any]] = {}

        self._connected = False
        self._broken = False
        self._connection_id: str | None = None
        self._connect_count = 0
        self._close_count = 0
        self._call_count = 0
        self._connection_seq = 0
        self.call_history: list[dict[str, Any]] = []

    # -- 属性 --------------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_broken(self) -> bool:
        return self._broken

    @property
    def connection_id(self) -> str | None:
        return self._connection_id

    @property
    def server_info(self) -> dict[str, Any]:
        return copy.deepcopy(self._server_info)

    @property
    def connect_count(self) -> int:
        return self._connect_count

    @property
    def close_count(self) -> int:
        return self._close_count

    @property
    def call_count(self) -> int:
        return self._call_count

    # -- 注册与模拟 --------------------------------------------------------

    def register_tool(self, tool_name: str, handler_or_response: Any) -> None:
        """注册工具响应：固定 dict、可调用处理器或异常。"""
        if not isinstance(tool_name, str) or not tool_name:
            raise ValueError("tool_name 必须为非空字符串")
        self._handlers[tool_name] = handler_or_response

    def enqueue_tool_responses(self, tool_name: str, responses: list[Any]) -> None:
        """为工具追加按顺序弹出的响应队列。"""
        if not isinstance(tool_name, str) or not tool_name:
            raise ValueError("tool_name 必须为非空字符串")
        queue = self._queues.setdefault(tool_name, deque())
        for item in responses:
            if callable(item) or isinstance(item, BaseException) or (
                isinstance(item, type) and issubclass(item, BaseException)
            ):
                queue.append(item)
            else:
                queue.append(copy.deepcopy(item))

    def simulate_disconnect(self) -> None:
        """模拟长连接意外中断（锁存断链态，严禁静默自动重启）。"""
        self._connected = False
        self._broken = True
        self._connection_id = None

    # -- 公开接口 ----------------------------------------------------------

    def connect(self) -> dict[str, Any]:
        if self._connected:
            return copy.deepcopy(self._server_info)
        self._connection_seq += 1
        self._connection_id = f"mock-{self._connection_seq}"
        self._connected = True
        self._broken = False
        self._connect_count += 1
        return copy.deepcopy(self._server_info)

    def list_tools(self) -> list[dict[str, Any]]:
        if not self._connected:
            if self._auto_connect:
                self.connect()
            else:
                raise TransportError(
                    "未连接：请先调用 connect() 并全程复用同一长连接"
                )
        return copy.deepcopy(self._tools_catalog)

    def _resolve_response(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        queue = self._queues.get(tool_name)
        if queue:
            item = queue.popleft()
            if isinstance(item, BaseException):
                raise item
            if isinstance(item, type) and issubclass(item, BaseException):
                raise item()
            if callable(item):
                return item(copy.deepcopy(arguments))
            return copy.deepcopy(item)
        if tool_name not in self._handlers:
            raise TransportError(f"Mock 传输层未注册工具：{tool_name}")
        handler = self._handlers[tool_name]
        if isinstance(handler, BaseException):
            raise handler
        if isinstance(handler, type) and issubclass(handler, BaseException):
            raise handler()
        if callable(handler):
            return handler(copy.deepcopy(arguments))
        if isinstance(handler, dict):
            return copy.deepcopy(handler)
        return copy.deepcopy(handler)

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        # 与真实传输层同等的策略兜底
        safe_args = policy.sanitize_and_validate_arguments(tool_name, arguments)
        if not self._connected:
            if self._auto_connect:
                self.connect()
            else:
                raise TransportError(
                    "未连接：请先调用 connect() 并全程复用同一长连接"
                )
        self._call_count += 1
        record = {
            "tool_name": tool_name,
            "arguments": copy.deepcopy(safe_args),
            "connection_id": self._connection_id,
            "call_index": self._call_count,
        }
        self.call_history.append(record)
        response = self._resolve_response(tool_name, safe_args)
        if isinstance(response, dict):
            return copy.deepcopy(response)
        return {"result": copy.deepcopy(response)}

    def close(self) -> None:
        if not self._connected and self._connection_id is None and not self._broken:
            return
        self._connected = False
        self._broken = False
        self._connection_id = None
        self._close_count += 1
