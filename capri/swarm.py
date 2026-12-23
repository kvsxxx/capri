from capri import Instance

import json
import subprocess
import sys
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, sleep
from typing import Iterator, Literal, Optional

from ollama import list as ollama_list_models

ThinkingEffort = Optional[Literal['low', 'medium', 'high']]


def available_models() -> list[str]:
    return [
        model.model
        for model in ollama_list_models().models
        if model.details.family and model.details.family.startswith("qwen")
    ]

class SwarmAgent(Instance):
    SYSTEM_PROMPT = ""
    
    task_id: str
    """Ein kurzer Deskriptor zum Identifizieren"""
    
    @property
    def instruction(self) -> str:
        """Initial task instruction."""
        return self._instruction
    
    @property
    def last_message(self) -> str:
        return self.messages[-1]
    
    def __init__(self, system_prompt: str, model: str, thinking: ThinkingEffort = None, temperature: float = None):
        self.SYSTEM_PROMPT = system_prompt
        self.MODEL = model
        super().__init__()
        self.temperature = temperature

        self.thread: Thread | None = None
        self.process: subprocess.Popen[str] | None = None
        self._process_lock = Lock()
        self.completed = Event()
        self.cancel_requested = Event()
        self.result: str | None = None
        self.error: Exception | None = None
        self._instruction = ""

    def task(self, task: str) -> Thread:
        """Startet im Hintergrund zu arbeiten."""
        if self.thread is not None:
            raise RuntimeError(f"Agent {self.task_id!r} wurde bereits gestartet.")

        self._instruction = task
        self.add_message("user", task)
        self.thread = Thread(
            target=self._run_task,
            args=(task,),
            name=f"swarm-agent-{self.task_id}",
            daemon=True,
        )
        self.thread.start()
        return self.thread

    def _run_task(self, task: str) -> None:
        try:
            if self.cancel_requested.is_set():
                return

            request = {
                "system_prompt": self.SYSTEM_PROMPT,
                "model": self.model,
                "thinking": self.Settings.think,
                "temperature": self.temperature,
                "task_id": self.task_id,
                "task": task,
            }
            with self._process_lock:
                if self.cancel_requested.is_set():
                    return
                self.process = subprocess.Popen(
                    [sys.executable, "-m", "capri._swarm_worker"],
                    cwd=Path(__file__).resolve().parent.parent,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                process = self.process

            stdout, stderr = process.communicate(json.dumps(request))
            if self.cancel_requested.is_set():
                return
            if process.returncode != 0 and not stdout.strip():
                detail = stderr.strip() or f"Worker exited with code {process.returncode}"
                raise RuntimeError(detail)

            try:
                response = json.loads(stdout.splitlines()[-1])
            except (IndexError, json.JSONDecodeError) as exc:
                detail = stderr.strip() or "Worker returned an invalid response."
                raise RuntimeError(detail) from exc

            if "error" in response:
                raise RuntimeError(response["error"])
            self.result = response["result"]
            self.messages = response["messages"]
        except Exception as exc:
            self.error = exc
        finally:
            self.completed.set()
    
    def kill(self):
        """Beendet den Worker-Prozess sofort, falls er bereits gestartet wurde."""
        with self._process_lock:
            if self.completed.is_set():
                return
            self.cancel_requested.set()
            if self.process is not None and self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=5)
        

class SwarmOwner(Instance):
    SYSTEM_PROMPT = """Du bist der Manager eines Agentenschwarms. Teile eine Aufgabe an passende Agenten auf, koordiniere sie und fasse ihre Ergebnisse zusammen.
    Rufe vor dem Start eines Agenten list_available_models auf und verwende einen der dort gelisteten exakten Modellnamen.
    Führe die Arbeit mit Toolcalls aus.
    
    Stelle sicher, dass du thinking und modelsize sehr vorsichtig verteilst, wenn du einen Worker startest. Du hast nicht unendlich resourcen auf dem System.
    Überlege anhand ovn den vorhandenen Modellen, welches es sich lohnt auszuwählen, ob thinking nötig ist, und wenn ja wieviel. Overkill nicht für die Aufgabe. 
    
    Wenn es beispielsweise darum geht, eine simple Matheaufgabe zu lösen, brauchst du kein 8b Modell mit thinking=high. Dafür reicht ein simples 0.5-4b Modell meist
    sogar komplett ohne thinking.
    """
    
    def __init__(self, swarm: 'AgentSwarm', task: str):
        super().__init__("qwen3:8b")
        self.swarm = swarm
        self.task = task
        """Die Aufgabenbeschreibung"""
        self.result = self.message(task)
        """Das Ergebnis. Wird gesetzt durch `self.message`"""
        
    class Tools:
        swarm: 'AgentSwarm'
        def start_agent(self, model: str, task_id: str, system_prompt: str, thinking_effort: ThinkingEffort, instruction_message: str, model_temperature: float):
            """Erstellt einen neuen Agent.
            
            model: Exakter Modellname aus list_available_models, z.B. qwen3:8b.
            task_id: Eine extrem kurze Beschreibung des Tasks, damit du ihn später leicht identifizieren kannst.
            system_prompt: Ein Systemprompt dass du dem Modell gibst, um Regeln, Instruktionen, Vorgehensweisen etc. vorzugeben.
            thinking_effort: Wie viel der Agent denken soll. None wenn er den Denkprozess überspringen soll. 
            instruction_message: Die erste Nachricht, die den Agenten startet. Gib hier die konkrete Instruktion an.
            model_temperature: wie "kreativ" das modell sein soll 
            """
            models = available_models()
            if model not in models:
                return (
                    f"Unbekanntes oder nicht verfügbares Modell {model!r}. "
                    f"Verfügbare Qwen-Modelle: {', '.join(models) or 'keine'}"
                )
            agent = self.swarm.add(task_id, SwarmAgent(system_prompt, model, thinking_effort, model_temperature))
            agent.task(instruction_message)
            return agent.task_id

        def list_available_models(self) -> str:
            """Liefert die aktuell verfügbaren Qwen-Modelle und ihre exakten Namen.

            Rufe dieses Tool vor start_agent auf und verwende einen Namen aus
            der zurückgegebenen Liste als model.
            """
            models = available_models()
            return "\n".join(models) if models else "Keine Qwen-Modelle verfügbar."
            
        def get_agent(self, task_id: str, messages_n: int = 2) -> str:
            """
            Hiermit kannst du den Status eines Agent anschauen. Du siehst die letzten `messages_n` Nachrichten.
            
            task_id: Die task_id zum Identifizieren.
            """
            agent = self.swarm.get_by_role(task_id)
            if not agent:
                return f"Kein Agent mit task_id *{task_id}*"
            status = "abgeschlossen" if agent.completed.is_set() else "läuft"
            if agent.completed.is_set() and agent.cancel_requested.is_set():
                status = "abgebrochen"
            elif agent.error is not None:
                status = f"fehlgeschlagen: {agent.error}"
            messages = [
                f'**{message["role"]}**: {message.get("content", "")}'
                for message in agent.messages[-messages_n:]
            ]
            return f"Status: {status}\n" + ("-" * 10).join(messages)
        
        def list_all_agents(self):
            """Listet alle aktuell laufenden Agents auf mit ihrer TaskID"""
            response = ""
            if self.swarm.length == 0:
                return "Keine Agenten vorhanden."
                
            for agent in self.swarm:
                status = "abgeschlossen" if agent.completed.is_set() else "läuft"
                if agent.completed.is_set() and agent.cancel_requested.is_set():
                    status = "abgebrochen"
                elif agent.error is not None:
                    status = f"fehlgeschlagen: {agent.error}"
                response += f"**{agent.task_id}** ({status}): {agent.instruction}\n"
            return response
            
        def kill_agent(self, task_id: str):
            """Hiermit kannst du einen Agenten abschalten, wenn du es für richtig hälst."""
            agent = self.swarm.get(task_id)
            if not agent:
                return f"Kein Agent mit task_id {task_id}"
            if agent.completed.is_set():
                return f"Agent {task_id} ist bereits abgeschlossen."
            
            agent.kill()
            return f"Agent {task_id} wurde gewaltsam beendet."
            
        def wait_for_message(self, task_id: str | None = None, timeout: int = 1000):
            """Wartet auf eine Nachricht von einem Agent. 
            
            task_id: task id vom Agent auf dessen Nachricht gewartet wrden soll. Falls nicht angegeben, wird auf irgendeine Nachricht gewartet.
            timeout: Timeout in Sekunden.
            """
            if task_id is not None:
                agent = self.swarm.get(task_id)
                if agent is None:
                    return f"Kein Agent mit task_id {task_id}"
                agents = (agent,)
            else:
                agents = self.swarm.all_agents

            deadline = monotonic() + timeout
            while True:
                finished = [a for a in agents if a.completed.is_set()]
                if len(finished) > 0:
                    agent = finished[0]
                    if agent.cancel_requested.is_set():
                        return f"Agent {agent.task_id} wurde abgebrochen."
                    if agent.error is not None:
                        return f"Agent {agent.task_id} fehlgeschlagen: {agent.error}"
                    return agent.result or ""
                remaining = deadline - monotonic()
                if remaining <= 0:
                    return f"Timeout von {timeout} Sekunden abgelaufen ohne Antwort"
                sleep(min(0.1, remaining))
                

class AgentSwarm:
    def __init__(self, task: str):
        self.agents: dict[str, SwarmAgent] = {}
        self.owner = SwarmOwner(self, task)

    def collect_agent_results(self, timeout: int = 1000) -> str:
        """Wait for all started agents and return their outcomes."""
        agents = self.all_agents
        if not agents:
            return "Der Orchestrator hat keine Subagenten gestartet."

        deadline = monotonic() + timeout
        for agent in agents:
            remaining = deadline - monotonic()
            if remaining > 0:
                agent.completed.wait(remaining)

        outcomes = []
        for agent in agents:
            if not agent.completed.is_set():
                outcome = f"Zeitüberschreitung nach {timeout} Sekunden; Agent läuft noch."
            elif agent.cancel_requested.is_set():
                outcome = "abgebrochen"
            elif agent.error is not None:
                outcome = f"fehlgeschlagen: {agent.error}"
            else:
                outcome = agent.result or "(keine Antwort)"
            outcomes.append(f"{agent.task_id}:\n{outcome}")

        return "Ergebnisse der Subagenten:\n" + "\n\n".join(outcomes)
    
    @property
    def length(self):
        return len(self.agents)
    @property
    def all_agents(self) -> tuple[SwarmAgent]:
        return tuple(self.agents.values())
    
    def add(self, task_id: str, agent: SwarmAgent) -> SwarmAgent:
        tid = task_id.lower()
        if tid in self.agents:
            raise ValueError(f"Ein Agent mit task_id {tid!r} existiert bereits.")
        self.agents[tid] = agent
        agent.task_id = tid
        return agent
    
    def get(self, task_id: str) -> SwarmAgent | None:
        """Holt einen Agenten anhand seiner task_id."""
        return self.agents.get(task_id.lower())
        
    def get_by_role(self, role: str) -> SwarmAgent | None:
        return self.get(role)
    
    def kill(self, task_id: str):
        agent = self.get(task_id)
        if agent is not None:
            agent.kill()
    
    
    def __iter__(self) -> Iterator[SwarmAgent]:
        return iter(self.agents.values())