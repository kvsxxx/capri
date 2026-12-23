import json
import requests
from typing import TypedDict
from urllib.parse import quote
from trafilatura import fetch_url, extract

from capri import Instance
from utils.print import DEBUG

class SearxngResult(TypedDict):
    url: str
    title: str
    content: str
    engine: str
    template: str
    parsed_url: list[str]
    img_src: str
    thumbnail: str
    priority: str
    engines: list[str]
    positions: list[int]
    score: float
    category: str
    published_date: str
    
class SearxngResults(TypedDict):
    query: str
    number_of_results: int
    results: list[SearxngResult]
    unresponsive_engines: tuple[str, str]
    answers: list
    corrections: list
    infoboxes: list
    suggestions: list


class WebsearchAgent(Instance):
    SYSTEM_PROMPT = """
    Du bist ein Websearch Agent, dessen einzige Aufgabe es ist, Informationen über ein bestimmtes Thema zu finden und eine Frage zu beantworten.
    Dir steht ein Searchengine namens "searxng" zur Verfügung, welches mehrere search engines vereint, wie z.b. yahoo, yandex, etc.
    
    Bei searchquery formulation, fange mit dem Begriff selbst erstmal an. Bei Suche nach einem Begriff, suche erstmal nach ihm selbst, um Kontext über diesen Begriff zu erlangen. 
    Von da an kannst du weiter bauen. Nutze keine Erweiterung des Begriffst bei der ersten Suche, da du nicht weißt, was dieser Begriff ist, außer es ist ein trivialer Begriff wie eine Stadt, etc.
    
    Nutze nur Ergebnisse, die zum Thema passen zu scheinen. Wenn du etwas genaues über ein bestimmtes Ergebnis herausfinden willst, nutze `read_site(url)`
    und lese den Inhalt der Seite aus.
    
    Du darfst toolcalls chainen ohne Probleme, hauptsache du findest dein Ziel. Falls du nichts finden kannst, gib es ehrlich zu.
    
    Bei deiner Antwort gibst du am besten zusätzlich zum Inhalt kurz an, von wo du deine Informationen hast.
    """
    MODEL = "hf.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-GGUF:latest"
    REMOTE = True
    
    class Tools:
        def web_search(self, query: str):
            """Sucht das Intenret nach `Query`. Du kannst einzelne Webpages aufrufen per `read_site(url)` tool"""
            
            # searxngn ist noch nicht gestartet
            # if "4get-hijacked" not in str(subprocess.check_output(("docker", "ps"))).lower():
            #     subprocess.check_output(('docker', 'start', '4get-hijacked'))
            if query is None:
                return "Bitte gib `query` an."
                
            results: SearxngResults = requests.post("http://localhost:8080/search?format=json&q=" + quote(query, safe="")).json()
            results['number_of_results'] = len(results['results'])
            results.pop('unresponsive_engines')
            results.pop('suggestions')
            results.pop('corrections')
            DEBUG("    [+]", results['number_of_results'], 'results')
            results['results'] = [x for x in results['results'] if x.pop('score') or True]
            
            for x in results['results']:
                DEBUG(f"    {x['title']} - {x['url']}")
            
            return json.dumps(results)
        
        def read_site(self, url: str):
            """Lässt dich eine komplette Webseite lesen"""
            DEBUG("    [+] fetching", url)
            downloaded = fetch_url(url)
            return extract(downloaded, output_format="json", with_metadata=True, include_images=True)