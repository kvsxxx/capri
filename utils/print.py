L_ERROR = 2
L_DEBUG = 1
L_NONE = 0


LEVEL = L_ERROR


def DEBUG(*args, **kwargs):
    if LEVEL <= L_DEBUG:
        print(*args, **kwargs)
def ERROR(*args, **kwargs):
    if LEVEL <= L_ERROR:
        print(*args, **kwargs)
