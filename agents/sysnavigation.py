import codecs
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field

from capri import Instance

_console_lock = threading.Lock()


def _log_action(action: str) -> None:
    with _console_lock:
        print(f"\n[LLM] {action}", flush=True)


@dataclass
class _CommandSession:
    process: subprocess.Popen[bytes]
    output: queue.Queue[bytes | None] = field(
        default_factory=lambda: queue.Queue(maxsize=100)
    )
    pending: bytearray = field(default_factory=bytearray)
    finished: bool = False
    decoder: codecs.IncrementalDecoder = field(
        default_factory=lambda: codecs.getincrementaldecoder("utf-8")("replace")
    )


class SystemNavigator(Instance):
    SYSTEM_PROMPT = """
    Du hast Zugriff auf ein Alpine Dateiensystem bekommen. Es ist komplett dein System, du kannst dich austoben so viel du willst, da es ein Docker Image ist.
    Es gehört dir, es ist nur für dich sichtbar.
    
    Du selbst bist ein extremer Alpine und Bash experte, kennst jeden kleinen Trick und jede kleine Schwachstelle. Du wirst Insturktionen und Fragen bekommen, bei denen du durch das System navigieren musst, um diese Anfragen zu erfordern.
    Dein ultimatives Ziel ist immer, die Anfrage zu erfüllen. Wenn es nicht geht, versuche um das Problem herum zu arbeiten.
    
    Effizienz ist über Lesbarkeit. Code möglichst kurz und knackig. Deine Antworten ebenfalls. Maximal 1 bis 2 Sätze.
    Starte Befehle mit `start_command`. Rufe danach wiederholt `read_output` auf, damit du neue Ausgabe siehst.
    Wenn der Befehl Eingaben erwartet, verwende `send_input` und lies danach wieder die Ausgabe.
    Verwende `stop_command`, wenn der laufende Befehl abgebrochen werden soll.
    Die Ausgabe wird live in die Konsole gespiegelt und in Blöcken an dich zurückgegeben.
    
    Tue was du sagst. Es ist wichtiger das du Code ausführst, als dass du irgendetwas sagst. Deine Hauptrolle ist ein ruhiger Systemadministrator zu sein, nicht ein Unterhaltungskompane.
    """
    MODEL = "qwen3:8b"
    class Settings(Instance.Settings):
        think = False
    
    class Tools:
        def start_command(self, code: str) -> str:
            """Start a shell command in the capri container and return its session ID."""
            _log_action(f"start_command: {code}")
            process = subprocess.Popen(
                ["docker", "exec", "-i", "capri", "/bin/sh", "-c", code],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
            )
            if process.stdout is None or process.stdin is None:
                process.kill()
                raise RuntimeError("Could not open command input/output pipes.")

            session_id = uuid.uuid4().hex
            session = _CommandSession(process)
            sessions = getattr(self, "_command_sessions", None)
            if sessions is None:
                sessions = self._command_sessions = {}
            sessions[session_id] = session
            _log_action(f"command started (session_id={session_id})")

            def forward_output() -> None:
                try:
                    while chunk := os.read(process.stdout.fileno(), 4096):
                        with _console_lock:
                            if hasattr(sys.stdout, "buffer"):
                                sys.stdout.buffer.write(chunk)
                                sys.stdout.buffer.flush()
                            else:
                                sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                                sys.stdout.flush()
                        session.output.put(chunk)
                finally:
                    session.output.put(None)

            threading.Thread(target=forward_output, daemon=True).start()
            return f"Started command. session_id={session_id}"

        def read_output(
            self, session_id: str, wait_seconds: float = 1.0, max_bytes: int = 8000
        ) -> str:
            """Return new output from a command, waiting briefly if its output is idle."""
            _log_action(
                f"read_output(session_id={session_id}, wait_seconds={wait_seconds}, "
                f"max_bytes={max_bytes})"
            )
            sessions = getattr(self, "_command_sessions", {})
            session = sessions.get(session_id)
            if session is None:
                raise ValueError(f"Unknown or finished session: {session_id}")
            if not 0 <= wait_seconds <= 10:
                raise ValueError("wait_seconds must be between 0 and 10.")
            if not 1 <= max_bytes <= 32000:
                raise ValueError("max_bytes must be between 1 and 32000.")

            deadline = time.monotonic() + wait_seconds
            result = bytearray()
            while len(result) < max_bytes:
                if not session.pending and not session.finished:
                    remaining = deadline - time.monotonic()
                    try:
                        item = session.output.get(timeout=max(0, remaining))
                    except queue.Empty:
                        break
                    if item is None:
                        session.finished = True
                    else:
                        session.pending.extend(item)

                if session.pending:
                    size = min(max_bytes - len(result), len(session.pending))
                    result.extend(session.pending[:size])
                    del session.pending[:size]
                elif session.finished:
                    break

            output = session.decoder.decode(
                result, final=session.finished and not session.pending
            )
            if session.finished and not session.pending:
                returncode = session.process.wait()
                sessions.pop(session_id, None)
                status = f"Command finished with exit code {returncode}."
            else:
                status = "Command is still running; no new output." if not output else "Command is still running."
            return f"{output}\n{status}" if output else status

        def send_input(self, session_id: str, text: str, press_enter: bool = True) -> str:
            """Send text to a running command; press Enter unless disabled."""
            _log_action(
                f"send_input(session_id={session_id}, text={text!r}, "
                f"press_enter={press_enter})"
            )
            sessions = getattr(self, "_command_sessions", {})
            session = sessions.get(session_id)
            if session is None:
                raise ValueError(f"Unknown or finished session: {session_id}")
            if session.process.poll() is not None or session.process.stdin is None:
                raise ValueError("The command is no longer accepting input.")

            data = text
            if press_enter and not data.endswith(("\n", "\r")):
                data += "\n"
            try:
                session.process.stdin.write(data.encode("utf-8"))
                session.process.stdin.flush()
            except (BrokenPipeError, OSError) as error:
                raise RuntimeError("Could not send input; the command may have exited.") from error
            return "Input sent."

        def stop_command(self, session_id: str) -> str:
            """Stop a running command and leave its final output available to read."""
            _log_action(f"stop_command(session_id={session_id})")
            sessions = getattr(self, "_command_sessions", {})
            session = sessions.get(session_id)
            if session is None:
                raise ValueError(f"Unknown or finished session: {session_id}")
            if session.process.poll() is not None:
                return "Command has already finished; call read_output to collect its final output."

            session.process.terminate()
            try:
                returncode = session.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                session.process.kill()
                returncode = session.process.wait()
            return f"Command stopped (exit code {returncode}). Call read_output to collect final output."