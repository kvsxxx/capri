from agents import Capri
from tools.speech import SpeechEngine

capri = Capri()
se = SpeechEngine()

@se.on_sentence
def prompt(text: str):
    capri.message(text)

se()
