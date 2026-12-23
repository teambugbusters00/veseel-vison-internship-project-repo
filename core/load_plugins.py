import importlib
from core.registry import DATASETS, MODELS, PREPROCESSORS


class ModelHandle:
    """
    Thin wrapper around a plugin-built nn.Module.

    Model plugins (see plugins/models/*.py) are registered as plain
    functions that return a raw torch.nn.Module. preflight.py,
    core/pipeline.py, and evaluate.py all access the network via
    `plugins["model"].model`, so this handle is what makes that
    attribute exist regardless of which model plugin is selected.
    """

    def __init__(self, model):
        self.model = model


def load_plugins(config, include_datasets=True):
    for module in [
        "plugins.datasets.siim_acr",
        "plugins.datasets.image_folder",
        "plugins.models.densenet121",
        "plugins.preprocessing.opencv_preprocess",
    ]:
        importlib.import_module(module)

    dcfg, mcfg, pcfg = config["dataset"], config["model"], config["preprocessing"]
    dataset_cls = DATASETS[dcfg["name"]]
    model_cls = MODELS[mcfg["name"]]
    prep_cls = PREPROCESSORS[pcfg["name"]]
    prep = prep_cls(pcfg)
    model = ModelHandle(model_cls(mcfg))

    datasets = None
    if include_datasets:
        datasets = {s: dataset_cls(dcfg, pcfg, split=s) for s in ("train", "val", "test")}

    return {"datasets": datasets, "model": model, "preprocessor": prep}
