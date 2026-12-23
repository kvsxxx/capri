from agents import Capri
from utils.speech import SpeechEngine

capri = Capri(tts=False)

while True:
    message = input(">> ")
    capri.message(message)

# se = SpeechEngine()

# @se.on_sentence
# def prompt(text: str):
#     capri.message(text)

# se()
