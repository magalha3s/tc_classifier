# External Libs
import torch
from dataloaders.shenzendataloader import ShenzenDataLoader
from rich.progress import Progress

# Local Files
from . import utils
from . import tracker

utils.print_ascii()

# Hyperparameters
LR = 0.001
BATCH_SIZE = 32
PATIENCE = 5
THRESHOLD = 0.5

# Model
print("\033[32m Model Setup Started\033[0m")

model = utils.get_model()
optimizer = torch.optim.Adam(params=model.classifier.parameters(), lr=LR)
criterion = torch.nn.BCEWithLogitsLoss()

Dataloader = ShenzenDataLoader(
    batch_size=64,
    lazy_load=True,
    shuffle=True
)


def calculate_metrics(y_true, y_logits):

    y_pred = (torch.sigmoid(y_logits) >= THRESHOLD).float()

    y_true = y_true.view(-1)
    y_pred = y_pred.view(-1)

    TP = ((y_pred == 1) & (y_true == 1)).sum().item()
    TN = ((y_pred == 0) & (y_true == 0)).sum().item()
    FP = ((y_pred == 1) & (y_true == 0)).sum().item()
    FN = ((y_pred == 0) & (y_true == 1)).sum().item()

    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    sp_value = (sensitivity * specificity) ** 0.5

    return sensitivity, specificity, sp_value


for itest in Dataloader:

    for Fold in itest:

        epoch = 0
        patience_limit = 0
        patience_loss = 2.5

        X_validation, y_validation = Fold["validation"]
        X_test, y_test = Fold["test"]

        i_fold, j_fold = Fold.get_id()

        while patience_limit < PATIENCE:

            model.train()

            train_loss = 0.0
            train_batches = 0

            for batch, X_train, y_train in enumerate(Fold["train"]):

                y_logits = model(X_train)
                loss = criterion(y_logits, y_train)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                train_batches += 1

            avg_train_loss = train_loss / max(train_batches, 1)

            with torch.inference_mode():

                train_sensitivity, train_specificity, train_sp = calculate_metrics(
                    y_train, y_logits
                )

            model.eval()

            with torch.inference_mode():

                y_logits_validation = model(X_validation)

                val_loss = criterion(
                    y_logits_validation,
                    y_validation
                )

                val_sensitivity, val_specificity, val_sp = calculate_metrics(
                    y_validation,
                    y_logits_validation
                )

            if val_loss.item() > patience_loss:
                patience_limit = 0
            else:
                patience_limit += 1

            tracker.write_track_file(
                i_fold=i_fold,
                j_fold=j_fold,
                data_type="validation",
                epoch=epoch,
                loss=val_loss.item(),
                sensitivity=val_sensitivity,
                specificity=val_specificity,
                sp_value=val_sp
            )

            epoch += 1

        model.eval()

        with torch.inference_mode():

            y_logits_test = model(X_test)

            test_loss = criterion(
                y_logits_test,
                y_test
            )

            test_sensitivity, test_specificity, test_sp = calculate_metrics(
                y_test,
                y_logits_test
            )

        tracker.write_track_file(
            i_fold=i_fold,
            j_fold=j_fold,
            data_type="test",
            epoch=epoch,
            loss=test_loss.item(),
            sensitivity=test_sensitivity,
            specificity=test_specificity,
            sp_value=test_sp
        )


