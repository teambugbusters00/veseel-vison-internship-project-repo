DATASETS = {}
MODELS = {}
PREPROCESSORS = {}


def register_dataset(name):
    def wrap(cls):
        DATASETS[name] = cls
        return cls
    return wrap


def register_model(name):
    def wrap(fn):
        MODELS[name] = fn
        return fn
    return wrap


def register_preprocessor(name):
    def wrap(fn):
        PREPROCESSORS[name] = fn
        return fn
    return wrap
