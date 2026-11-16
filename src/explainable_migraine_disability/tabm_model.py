"""How does TabM fit and predict inside one fold?

TabM is one network that holds 32 multilayer perceptrons sharing most of their weights. Each perceptron gives
its own prediction and the network predicts their average. I am searching the package default first and then
50 configurations drawn at random from the space of Gorishniy et al. 2025 at ICLR (Table 6 on p. 21). The
authors tune "typically, 50-100 iterations" (p. 18) and 50 is their lower end. Their Table 6 gives 50 to their
largest datasets and 100 to the others (p. 21). I choose 50 to save compute and accept a smaller search than
theirs. Every fit holds back a fifth of its rows and stops once the error on them stops falling. The training
follows the same paper (p. 18) and the authors' package `tabm`. The steps follow the diagram
`diagrams/model_tabm.puml`.
"""

import copy
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tabm
import torch

from explainable_migraine_disability import search
from explainable_migraine_disability.evaluation import FoldFit, FoldRows
from explainable_migraine_disability.preprocessing import (
    ENCODING_METRIC,
    ENCODING_ONE_HOT,
    MISSING_MEAN,
    MISSING_MEDIAN,
    MISSING_MODEL,
    SCALING_QUANTILE,
    SCALING_STANDARD,
    Levels,
    Preparation,
    PreparedRows,
)

CONFIGURATION_COUNT = 50
LAYER_COUNT_LOW, LAYER_COUNT_HIGH = 1, 5
WIDTH_LOW, WIDTH_HIGH = 64, 1024
DROPOUT_HIGH = 0.5  # The dropout rate is 0 or drawn uniform up to 0.5 with equal chances.
LEARNING_RATE_LOW, LEARNING_RATE_HIGH = 1e-4, 5e-3
# The weight decay is 0 or drawn log-uniform with equal chances.
WEIGHT_DECAY_LOW, WEIGHT_DECAY_HIGH = 1e-4, 1e-1
# The package README names AdamW with these two values as the default optimiser.
DEFAULT_LEARNING_RATE = 0.002
DEFAULT_WEIGHT_DECAY = 0.0003
# The paper trains with AdamW, clips the gradient norm to 1 and stops after 16 epochs without improvement.
GRADIENT_CLIP_NORM = 1.0
PATIENCE_EPOCHS = 16
# The paper sets a batch size per dataset and prints none below several thousand rows. Holzmueller et al. 2024
# https://doi.org/10.52202/079017-0837 fix 256 rows per batch for networks (Table C.7 on p. 42 of
# arXiv:2407.04491v3). The authors' example notebook trains with 256 too. It holds back a fifth of the
# training rows to stop on, as Kadra et al. 2021 do (p. 5).
BATCH_SIZE = 256
# Chosen for memory, as 2048 rows of 32 perceptrons of up to 1024 units hold about 270 MB of activations.
PREDICTION_BATCH_SIZE = 2048
HELD_BACK_SHARE = 0.2
EPOCH_CAP = 1000  # Chosen. A fit that reaches the cap before its patience runs out warns.
ENCODINGS = (ENCODING_METRIC, ENCODING_ONE_HOT)
MISSING_OPTIONS = (MISSING_MEDIAN, MISSING_MEAN, MISSING_MODEL)
# No source settles the scaling for answers of 3 to 11 levels, so the search draws it. TabArena searches
# the same choice for its linear model (Erickson et al. 2025 https://doi.org/10.52202/085713-0519 p. 42
# of arXiv:2506.16791v4). The default candidate takes the quantile scaling of the TabM authors.
SCALINGS = (SCALING_QUANTILE, SCALING_STANDARD)
DEFAULT_SETTINGS: dict = {}  # TabM.make() with 3 layers of 512 units, dropout 0.1 and 32 perceptrons.
DEFAULT_PREPARATION = Preparation(ENCODING_METRIC, MISSING_MEDIAN, scaling=SCALING_QUANTILE)
# Current torch builds ship no kernels for GPUs below compute capability 7.0, so those train on the CPU.
LOWEST_GPU_CAPABILITY = (7, 0)


def choose_the_device() -> torch.device:
    """I am choosing a GPU that the installed torch can run on and the CPU otherwise."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= LOWEST_GPU_CAPABILITY:
        return torch.device("cuda")
    return torch.device("cpu")


def fit_and_predict_tabm(
    rows: FoldRows, seed: int, levels: Levels, configuration_count: int = CONFIGURATION_COUNT
) -> FoldFit:
    """I am searching and fitting TabM on the training rows and predicting the held-out patients.

    Args:
        rows: What TabM may see in this fold.
        seed: The seed of the random search, the inner folds and the weights.
        levels: For each column its ordered levels or None.
        configuration_count: The number of random configurations after the default.

    Returns:
        The predictions for the held-out rows with the chosen candidate.
    """
    candidates = make_the_candidates(configuration_count, seed)
    result = search.search_and_predict(
        rows, candidates, predict_with_each_setting, levels, seed, fit_the_chosen
    )
    return FoldFit(
        predictions=result.predictions,
        hyperparameters=search.record_the_choice(result),
        model=result.model,
        search_trace=result.trace,
    )


def make_the_candidates(configuration_count: int, seed: int) -> list[search.Candidate]:
    """I am listing the default and then configurations drawn from the published space."""
    generator = np.random.default_rng(seed)
    drawn = [
        search.Candidate(
            {
                "n_blocks": int(generator.integers(LAYER_COUNT_LOW, LAYER_COUNT_HIGH + 1)),
                "d_block": int(generator.integers(WIDTH_LOW, WIDTH_HIGH + 1)),
                "dropout": float(generator.uniform(0.0, DROPOUT_HIGH)) if generator.random() < 0.5 else 0.0,
                "learning_rate": float(
                    np.exp(generator.uniform(*np.log([LEARNING_RATE_LOW, LEARNING_RATE_HIGH])))
                ),
                "weight_decay": (
                    float(np.exp(generator.uniform(*np.log([WEIGHT_DECAY_LOW, WEIGHT_DECAY_HIGH]))))
                    if generator.random() < 0.5
                    else 0.0
                ),
            },
            search.draw_a_preparation(generator, ENCODINGS, MISSING_OPTIONS, SCALINGS),
        )
        for _ in range(configuration_count)
    ]
    return [search.Candidate(DEFAULT_SETTINGS, DEFAULT_PREPARATION), *drawn]


def predict_with_each_setting(
    settings: list[dict], prepared: PreparedRows, outcome: np.ndarray, groups: np.ndarray | None, seed: int
) -> np.ndarray:
    """I am training one network per setting and predicting the other rows with the average of its 32 parts.

    Args:
        settings: The settings to fit.
        prepared: The standardised rows.
        outcome: The standardised outcome of the training rows.
        groups: The patient of each training row, which keeps the copies of one patient on one side.
        seed: The seed of the held-back rows, the weights and the batches.

    Returns:
        One row of predictions per setting in the order given.
    """
    return np.vstack([fit_the_chosen(setting, prepared, outcome, groups, seed)[1] for setting in settings])


@dataclass(frozen=True)
class TrainedNetwork:
    """Holds a trained network with what rebuilds it.

    Attributes:
        network: The network in its best state.
        architecture: The architecture values of the chosen setting.
        input_width: The number of prepared columns the network reads.
    """

    network: tabm.TabM
    architecture: dict
    input_width: int


def fit_the_chosen(
    setting: dict, prepared: PreparedRows, outcome: np.ndarray, groups: np.ndarray | None, seed: int
) -> tuple[TrainedNetwork, np.ndarray]:
    """I am training one network with one setting and returning it with its predictions for the other rows.

    The held-back rows depend on the seed and the groups alone, so every setting of one search stops on the
    same rows.
    """
    # 1. Holding back a fifth of the rows to stop on and moving the rows to the device.
    fit_rows, stop_rows = search.hold_back_rows(len(outcome), groups, HELD_BACK_SHARE, seed)
    device = choose_the_device()
    train = torch.as_tensor(prepared.train, dtype=torch.float32, device=device)
    target = torch.as_tensor(outcome, dtype=torch.float32, device=device)
    fit_part, stop_part = (train[fit_rows], target[fit_rows]), (train[stop_rows], target[stop_rows])
    # 2. Training the network until its held-back error stops falling.
    network = train_one_network(setting, fit_part, stop_part, seed)
    # 3. Predicting the other rows with the average of the 32 parts.
    other = torch.as_tensor(prepared.other, dtype=torch.float32, device=device)
    trained = TrainedNetwork(network, read_the_architecture(setting), int(train.shape[1]))
    return trained, predict_the_average(network, other).cpu().numpy()


def read_the_architecture(setting: dict) -> dict:
    """I am taking the architecture values out of a setting and leaving the optimiser values behind."""
    return {key: setting[key] for key in ("n_blocks", "d_block", "dropout") if key in setting}


def save_the_model(model: TrainedNetwork, path_stem: Path) -> Path:
    """I am saving the weights of a trained network on the CPU with its architecture and its input width."""
    path = path_stem.with_suffix(".pt")
    saved = {
        "weights": {name: tensor.cpu() for name, tensor in model.network.state_dict().items()},
        "architecture": model.architecture,
        "input_width": model.input_width,
    }
    torch.save(saved, path)
    return path


def load_the_model(path: Path) -> TrainedNetwork:
    """I am rebuilding a network saved by save_the_model and loading its weights."""
    saved = torch.load(path, weights_only=True, map_location="cpu")
    network = tabm.TabM.make(n_num_features=saved["input_width"], d_out=1, **saved["architecture"])
    network.load_state_dict(saved["weights"])
    network = network.to(choose_the_device())
    network.eval()
    return TrainedNetwork(network, saved["architecture"], saved["input_width"])


def train_one_network(
    setting: dict,
    fit_part: tuple[torch.Tensor, torch.Tensor],
    stop_part: tuple[torch.Tensor, torch.Tensor],
    seed: int,
) -> tabm.TabM:
    """I am training one network until its held-back error stops falling and keeping its best state.

    Args:
        setting: The architecture and optimiser values, empty for the default.
        fit_part: The rows and the outcome the weights learn from.
        stop_part: The held-back rows and their outcome.
        seed: The seed of the weights and of the batches.

    Returns:
        The network in the state with the smallest error on the held-back rows.
    """
    torch.manual_seed(seed)
    device = fit_part[0].device
    network = tabm.TabM.make(n_num_features=fit_part[0].shape[1], d_out=1, **read_the_architecture(setting))
    network = network.to(device)
    optimiser = torch.optim.AdamW(
        network.parameters(),
        lr=setting.get("learning_rate", DEFAULT_LEARNING_RATE),
        weight_decay=setting.get("weight_decay", DEFAULT_WEIGHT_DECAY),
    )
    best_error, best_state, epochs_without_gain = float("inf"), copy.deepcopy(network.state_dict()), 0
    for _ in range(EPOCH_CAP):
        # 1. Passing once over shuffled batches. Each of the 32 parts is trained on its own error.
        run_one_epoch(network, optimiser, fit_part)
        # 2. Scoring the average prediction on the held-back rows and keeping the best state.
        error = float(((predict_the_average(network, stop_part[0]) - stop_part[1]) ** 2).mean())
        if error < best_error:
            best_error, best_state, epochs_without_gain = error, copy.deepcopy(network.state_dict()), 0
            continue
        epochs_without_gain += 1
        if epochs_without_gain >= PATIENCE_EPOCHS:
            break
    else:
        warnings.warn(f"TabM reached the cap of {EPOCH_CAP} epochs before its patience ran out", stacklevel=2)
    network.load_state_dict(best_state)
    return network


def run_one_epoch(
    network: tabm.TabM, optimiser: torch.optim.Optimizer, fit_part: tuple[torch.Tensor, torch.Tensor]
) -> None:
    """I am taking one optimiser step per batch on the mean squared error of all 32 predictions.

    The package README asks that the mean loss of the parts is optimised and never the loss of their mean.
    """
    # 1. Switching the network to training.
    network.train()
    rows, target = fit_part
    # The order is drawn on the CPU so that one seed gives the same batches on every device.
    # 2. Stepping once per shuffled batch on the clipped gradient of the mean loss of the parts.
    for batch in torch.randperm(len(target)).to(rows.device).split(BATCH_SIZE):
        optimiser.zero_grad()
        each_part = network(rows[batch]).squeeze(-1)
        repeated_target = target[batch][:, None].expand_as(each_part)
        loss = torch.nn.functional.mse_loss(each_part, repeated_target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), GRADIENT_CLIP_NORM)
        optimiser.step()


def predict_with_the_network(model: TrainedNetwork, rows: np.ndarray) -> np.ndarray:
    """I am predicting prepared rows with a trained network on its device in batches of rows.

    Each row is predicted on its own, so the batches change no prediction. They keep the activations of the 32
    perceptrons small when an explanation predicts tens of thousands of rows.
    """
    device = next(model.network.parameters()).device
    predictions = []
    for start in range(0, len(rows), PREDICTION_BATCH_SIZE):
        batch = rows[start : start + PREDICTION_BATCH_SIZE]
        tensor = torch.as_tensor(batch, dtype=torch.float32, device=device)
        predictions.append(predict_the_average(model.network, tensor).cpu().numpy())
    return np.concatenate(predictions)


def predict_the_average(network: tabm.TabM, rows: torch.Tensor) -> torch.Tensor:
    """I am averaging the 32 predictions of the network for each row."""
    network.eval()
    with torch.inference_mode():
        return network(rows).squeeze(-1).mean(dim=1)
