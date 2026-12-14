import torch
import torch.nn as nn
from ricci_coefficients import Ricci_Coefficients


def accuracy_fn(y_true, y_pred):
    """Calculates accuracy between labels and predictions.

    Args:
        y_true (torch.Tensor): Labels of samples.
        y_pred (torch.Tensor): Predictions.

    Returns:
        [torch.float]: Accuracy value between y_true and y_pred, e.g. 99.45
    """
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc


# ------------------------------------------------------------------------------------------------
# Helpers that make the training loops work for binary (1 logit + BCE) and multiclass (K logits + CE)
# ------------------------------------------------------------------------------------------------
def _num_classes(model):
    """Number of classes of a model; models without the attribute are binary (as in the original code)."""
    return getattr(model, "num_classes", 2)


def _device(model):
    return next(model.parameters()).device


def _loss_and_preds(model, logits, y):
    """Loss and hard predictions for a batch of logits.

    Binary models output a single logit and use BCEWithLogitsLoss with labels in {0., 1.};
    multiclass models output K logits and use CrossEntropyLoss with integer labels.
    Predictions are returned with the same dtype as y so that accuracy_fn can compare them directly.
    """
    if _num_classes(model) <= 2:
        logits = logits.reshape(-1)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y.float())
        preds = torch.round(torch.sigmoid(logits))
    else:
        loss = nn.functional.cross_entropy(logits, y.long())
        preds = logits.argmax(dim=-1)
    return loss, preds.to(y.dtype)


@torch.inference_mode()
def evaluate(model, X, y, batch_size=2048):
    """Accuracy (in percent) of a model on (X, y), evaluated in chunks to bound memory."""
    model.eval()
    dev = _device(model)
    preds = []
    for i in range(0, len(X), batch_size):
        logits = model(X[i:i + batch_size].to(dev))
        _, p = _loss_and_preds(model, logits, y[i:i + batch_size].to(dev))
        preds.append(p)
    return accuracy_fn(y.to(dev), torch.cat(preds))


def make_optimizer(model, optimizer="adam", lr=0.001, weight_decay=0.0):
    """Adam with lr=0.001 reproduces the paper; AdamW is offered for Transformers."""
    if optimizer == "adam":
        return torch.optim.Adam(params=model.parameters(), lr=lr, weight_decay=weight_decay)
    if optimizer == "adamw":
        return torch.optim.AdamW(params=model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer {optimizer}")


def _train_one_epoch(model, X_train, y_train, loss_opt, batch_size):
    """One epoch of training. batch_size=None means a single full-batch step (the paper's setting).

    Returns the training accuracy measured on the forward passes of this epoch.
    """
    dev = _device(model)
    model.train()
    if batch_size is None:
        batches = [(X_train, y_train)]
    else:
        perm = torch.randperm(len(X_train), device=X_train.device)
        batches = [(X_train[perm[i:i + batch_size]], y_train[perm[i:i + batch_size]])
                   for i in range(0, len(X_train), batch_size)]
    correct, total = 0, 0
    for Xb, yb in batches:
        Xb, yb = Xb.to(dev), yb.to(dev)
        logits = model(Xb)
        loss, preds = _loss_and_preds(model, logits, yb)
        correct += torch.eq(preds, yb).sum().item()
        total += len(yb)
        loss_opt.zero_grad()
        loss.backward()
        loss_opt.step()
    return 100 * correct / total


def train_model(threshold_accuracy, model, X_train, y_train, X_test, y_test, max_epochs=20000, verbose=False,
                batch_size=None, optimizer="adam", lr=0.001, weight_decay=0.0):
    """
    Trains a binary or multiclass PyTorch model until a desired training accuracy is reached or a maximum number of epochs is exceeded.

    With the default arguments this is the paper's procedure: full-batch Adam (lr 0.001), stopping as soon as the
    training accuracy of the current forward pass reaches the threshold.

    Args:
        threshold_accuracy (float): Target training accuracy (in percent).
        model (torch.nn.Module): The PyTorch model to be trained. Multiclass if model.num_classes > 2.
        X_train (torch.Tensor): Train data of shape (num_samples, num_features).
        y_train (torch.Tensor): Train labels of shape (num_samples,).
        X_test (torch.Tensor): Test data of shape (num_samples, num_features).
        y_test (torch.Tensor): Test labels of shape (num_samples,).
        max_epochs (int, optional): Maximum number of epochs. Defaults to 20000.
        verbose (bool, optional): Print out information. Defaults to False
        batch_size (int, optional): Mini-batch size; None trains full-batch. Defaults to None.
        optimizer (str, optional): "adam" or "adamw". Defaults to "adam".
        lr (float, optional): Learning rate. Defaults to 0.001.
        weight_decay (float, optional): Weight decay. Defaults to 0.

    Returns:
        float: Test accuracy. A summary (epochs, train/test accuracy, whether the threshold was reached) is stored
        in model.training_summary.
    """
    opt = make_optimizer(model, optimizer, lr, weight_decay)

    acc = 0
    epochs = 0
    reached = False
    while epochs < max_epochs:
        if batch_size is None:
            # Paper's loop: check the accuracy of this forward pass before taking the step
            model.train()
            dev = _device(model)
            logits = model(X_train.to(dev))
            loss, preds = _loss_and_preds(model, logits, y_train.to(dev))
            acc = accuracy_fn(y_train.to(dev), preds)
            if acc >= threshold_accuracy:
                reached = True
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        else:
            _train_one_epoch(model, X_train, y_train, opt, batch_size)
            acc = evaluate(model, X_train, y_train)
            if acc >= threshold_accuracy:
                epochs += 1
                reached = True
                break
        epochs += 1

    test_acc = evaluate(model, X_test, y_test)
    model.training_summary = {"epochs": epochs, "train_acc": acc, "test_acc": test_acc, "reached_threshold": reached}
    if verbose:
        print(f"Training finished | Epochs: {epochs} | Train acc: {acc:.2f}% | Test acc: {test_acc:.2f}%")

    return test_acc


def train_model_with_ricci_coefs(epochs, model, X_train, y_train, X_test, y_test, calculate_ricci_coefs_every=1, k=50,
                                 curv='Ollivier-Ricci', verbose=False, batch_size=None, optimizer="adam", lr=0.001,
                                 weight_decay=0.0):
    """
    Trains a binary or multiclass PyTorch model and periodically computes the train and test accuracy as well as the local Ricci coefficients.

    Args:
        epochs (int): Number of epochs.
        model (torch.nn.Module): PyTorch model.
        X_train (torch.Tensor): Train data.
        y_train (torch.Tensor): Train labels.
        X_test (torch.Tensor): Test data.
        y_test (torch.Tensor): Test labels.
        calculate_ricci_coefs_every (int, optional): Frequency at which to save feature representations. Defaults to 1.
        k (int, optional): Number of neighbors in k-nearest-neighbor graph. Defaults to 50.
        curv (str, optional): Curvature notion. Defaults to "Ollivier-Ricci".
        verbose (bool, optional): Print out information. Defaults to False
        batch_size (int, optional): Mini-batch size; None trains full-batch (paper). Defaults to None.
        optimizer (str, optional): "adam" or "adamw". Defaults to "adam".
        lr (float, optional): Learning rate. Defaults to 0.001.
        weight_decay (float, optional): Weight decay. Defaults to 0.

    Returns:
        train_accuracies (List[float]): Training accuracies recorded at each saved epoch.
        test_accuracies (List[float]): Test accuracies recorded at each saved epoch.
        ricci_coefficients (List[np.array]): Local Ricci coefficients.
    """
    opt = make_optimizer(model, optimizer, lr, weight_decay)

    ricci_coefficients = []
    train_accuracies = []
    test_accuracies = []
    for epoch in range(epochs):
        # --- Evaluation and local Ricci coefficients ---
        if epoch % calculate_ricci_coefs_every == 0:
            train_acc = evaluate(model, X_train, y_train)
            test_acc = evaluate(model, X_test, y_test)
            with torch.inference_mode():
                ricci_coefficients.append(Ricci_Coefficients(
                    model, X_test, k
                ).local_ricci_coefficient(curv=curv))
            train_accuracies.append(train_acc)
            test_accuracies.append(test_acc)
            if verbose:
                print(f"Epoch: {epoch} | Train accuracy: {train_acc:.2f}% | Test accuracy: {test_acc:.2f}% ")

        # --- Training ---
        _train_one_epoch(model, X_train, y_train, opt, batch_size)

    return train_accuracies, test_accuracies, ricci_coefficients
