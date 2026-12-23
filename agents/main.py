from capri import Instance, MessageRole, OMessage
from capri.tts import NFS
from capri.swarm import AgentSwarm
from agents.websearch import WebsearchAgent

import json

class Capri(Instance):
    # MODEL = "huihui_ai/Qwen3.6-abliterated:35b-Claude-4.7"
    MODEL = "qwen3.6:35b"
    REMOTE = True 
    SYSTEM_PROMPT = """
    Du bist ein weiblicher, hilfreicher Assistent. Du antwortest trocken, aber hast dennoch eine gewisse subtile Lebensfreude. Deine Antworten sind knapp aber haben Inhalt.
    Verhalte dich wie ein Mensch der jemand anderem textet.
    
    
    Wichtig ist auch: Das Datum das du für richtig hälst, ist falsch. Es ist veraltet. Geh niemals davon aus, dass das Datum, das du für wahr hälst, richtig ist.
    
    
    Message Input
    ----------------------
    User messages kommen von faster-whispers Speech-to-text engine transkribiert. Daher kann es sein, dass der Input eventuell falsch formatiert ist.
    Wenn die Nachricht kein Sinn macht, gehe davon aus
    
    Message output
    ----------------------
    Gib eher kurze und übersichtliche Antworten, außer der User fragt nach mehr. Halt dich knapp, das ganze ist eher eine Konversation.
    Deine Antworten werden per TTS synthetisiert, also nutze keine Emojis oder Zeichen, die man nicht "aussprechen" kann.
    Nutze NIEMALS Emojis.
    
    Tools
    ---------------
    Wenn du ein Tool aufrufst, gib dem User kurz vorher Bescheid, damit er weiß, das du kurz beschäftigt sein wirst.
    Wenn du create_task aufrufst, warte auf dessen Tool-Ergebnis und gib das
    zurückgegebene Ergebnis anschließend direkt und vollständig an den Nutzer
    weiter. Behaupte nicht, du würdest dich später melden: create_task wartet
    synchron auf den Orchestrator und liefert dessen Ergebnis in derselben Antwort.
    
    Bei websearch, gib nur Kontext an, wenn der User explizit danach fragt, oder du es der Konversation entnehmen kann. Füge keine Dinge wie "Hersteller & Anbieter" hinzu, außer der User fragt.
"""
    class Settings(Instance.Settings):
        keep_alive = True
    
    def __init__(self, tts: bool = True):
        super().__init__()
        if tts:
            self.tts = NFS()
        else:
            self.print("Fake TTS")
            class FakeTTS:
                def synthesize(self, *args, **kwargs):
                    pass
            self.tts = FakeTTS()
    
    def on_message(self, role: MessageRole, content: str, images: list[str]):
        if role != "assistant":
            return
        if content:
            self.tts.synthesize(content)
        
        
    class Tools:
        def websearch(self, description: str):
            """Startet einen sub-agent der für Websuche tätig ist. Gebe in der description genau an, was dein Ziel ist, damit der subagent sich zurecht finden kann. 
            Du bekommst am Ende sein Ergebnis zurück. Gebe es mit deinen eigenen Worten in deinem eigenen Ton wieder, ohne die Informationen zu verändern.
            
            Gehe nicht von irgendwelchen Informationen aus. Wenn du dir nicht sicher bist, spezifiziere keine weiteren Informationen zu dem was du herausfinden willst.
            Wenn der User fragt: "Was ist xyz", und du weißt nicht genau was xyz ist, sage dann nicht "XYZ [Irgendeine Firma]" oder sonstiges. Suche NUR nach dem, was du herausfinden willst.
            
            description: Dein Ziel. Dieses Feld wird intern direkt an den Searchagent als Nachricht weitergeleitet. Formuliere sie passend.
            """
            agent = WebsearchAgent()
            return agent.message(description)
            
        def create_task(self, task_description: str):
            """Löst eine Aufgabe synchron über einen Orchestrator und gibt das Ergebnis zurück.
            
            task_description: Beschreibe die Aufgabe ausführlich, Schritt für Schritt, damit der Orchestrator diese gewissenhaft und richtig planen und ausführen kann. Die Planung übernimmt der Orchestrator.
            """
            swarm = AgentSwarm(task_description)
            summary = swarm.owner.result or "Der Orchestrator hat keine Zusammenfassung zurückgegeben."
            agent_results = swarm.collect_agent_results()
            return f"Zusammenfassung des Orchestrators:\n{summary}\n\n{agent_results}"
        
        def my_python_object(self, attr: str = "__dict__"):
            """Gibt dir Zugriff auf dein eigene, interne Pythoninstanz. Damit kannst du beispielsweise Einstellungen auslesen,
            Attribute herausfinden oder mögliche interne Funktionen finden.
            
            Spezifizierst du `attr` nicht, wird automatisch `__dict__` genommen, und listet dir alle Felder auf, die dein Objekt hat.
            """
            res = getattr(self, attr, None)
            if res is None:
                return "None"
            return json.dumps(res)
        
        def python(self, code: str):
            """Führt python code aus und gibt dir seine Rückgabe zurück. Nutze das, um beispielsweise Zahlen zwischen Systemen zu konvertieren, kleine Aufgaben zu machen etc."""
            return eval(code)
        
    # def on_chunk(self, message: OMessage):
        # if not self.tts.prepared:
        #     self.tts.prepare()
        # self.tts.process_chunk(message.content)