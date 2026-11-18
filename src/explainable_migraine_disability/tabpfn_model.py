"""How does TabPFN predict inside one fold?

TabPFN is a network trained beforehand on synthetic datasets. It reads the training rows of a fold as context
and predicts the held-out patients in one forward pass without updating its weights. It treats missing answers
itself, so it receives the rows with their gaps. It runs at the package defaults because TabPFN is built to
predict without tuning. Its authors report it "with all methods using default settings" (Hollmann et al.
2025 https://doi.org/10.1038/s41586-024-08328-6 p. 4). The steps follow the diagram
`diagrams/model_tabpfn.puml`.
"""

import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion
from tabpfn.model_loading import get_cache_dir, load_fitted_tabpfn_model, save_fitted_tabpfn_model

from explainable_migraine_disability.evaluation import FoldFit, FoldRows
from explainable_migraine_disability.preprocessing import Levels, PreparedRows

# TabPFN v2 is the model of Hollmann et al. 2025. The package's own constructor for a version sets the
# defaults of that version.
MODEL_VERSION = ModelVersion.V2


def fit_and_predict_tabpfn_default(rows: FoldRows, seed: int, levels: Levels) -> FoldFit:
    """I am passing the training rows as context and predicting with the default setting.

    Args:
        rows: What TabPFN may see in this fold.
        seed: The seed of the model.
        levels: Unused because the default arm treats every column as a number.

    Returns:
        The predictions for the held-out rows.
    """
    model = TabPFNRegressor.create_default_for_version(MODEL_VERSION, random_state=seed)
    model.fit(rows.train_predictors, rows.train_outcome)
    hyperparameters = {"arm": "default", "model_version": MODEL_VERSION.value}
    predictions = model.predict(rows.test_predictors)
    return FoldFit(predictions=predictions, hyperparameters=hyperparameters, model=model)


def fit_the_chosen(
    setting: dict, prepared: PreparedRows, outcome: np.ndarray, groups: np.ndarray | None, seed: int
) -> tuple[TabPFNRegressor, np.ndarray]:
    """I am fitting TabPFN at its defaults and returning it with its predictions for the other rows.

    The importance study refits the default this way without a predictor. The setting is always empty.
    """
    model = TabPFNRegressor.create_default_for_version(MODEL_VERSION, random_state=seed)
    model.fit(prepared.train, outcome)
    return model, model.predict(prepared.other)


def save_the_model(model: TabPFNRegressor, path_stem: Path) -> Path:
    """I am saving a fitted TabPFN with its fitted state and settings but without the shared weights.

    The package's own save keeps the training rows the model holds as context. It leaves out the
    foundation weights that every fit shares and that the package downloads once.
    """
    path = path_stem.with_suffix(".tabpfn_fit")
    save_fitted_tabpfn_model(model, path)
    return path


def load_the_model(path: Path) -> TabPFNRegressor:
    """I am loading a TabPFN saved by save_the_model onto the device the package finds.

    The saved settings name the weights file by its full path on the machine that fitted the model. On another
    machine I look for the file of the same name in this machine's TabPFN cache, so the weights it reads are
    the same file and only their folder differs.
    """
    with zipfile.ZipFile(path) as archive:
        settings = json.loads(archive.read("init_params.json"))
        weights = settings.get("model_path")
        if not isinstance(weights, str) or weights == "auto" or Path(weights).is_file():
            return load_fitted_tabpfn_model(path)
        settings["model_path"] = str(get_cache_dir() / Path(weights).name)
        with tempfile.TemporaryDirectory() as folder:
            moved = Path(folder) / path.name
            with zipfile.ZipFile(moved, "w", zipfile.ZIP_DEFLATED) as copy:
                for member in archive.namelist():
                    content = json.dumps(settings) if member == "init_params.json" else archive.read(member)
                    copy.writestr(member, content)
            return load_fitted_tabpfn_model(moved)
