"""Training curve plot."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training_curves(history_df, save_path):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history_df["epoch"], history_df["train_loss"], marker="o", label="Training loss")
    plt.plot(history_df["epoch"], history_df["val_loss"], marker="o", label="Validation loss")
    plt.xlabel("Epoch"); plt.ylabel("CTC loss"); plt.legend(); plt.grid(True)
    plt.title("Training and Validation Loss")

    plt.subplot(1, 2, 2)
    plt.plot(history_df["epoch"], history_df["val_cer"], marker="o")
    plt.xlabel("Epoch"); plt.ylabel("CER"); plt.grid(True)
    plt.title("Validation CER")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
