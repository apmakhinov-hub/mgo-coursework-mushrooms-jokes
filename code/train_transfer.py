# -*- coding: utf-8 -*-
"""Chapter 2: transfer learning for edible/poisonous mushroom classification.
Runs in WSL (TensorFlow GPU). Dataset: /root/mgo/data/{edible,poisonous}.
"""
import os, json, time, csv, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, applications, callbacks
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = "/root/mgo/data"
OUT = "/root/mgo/out/ch2"
IMG_SIZE = 224
BATCH = 32
SEED = 42
VAL_SPLIT = 0.30
EPOCHS = int(os.environ.get("EPOCHS", "20"))
MODELS = os.environ.get("MODELS", "MobileNetV2,EfficientNetB0,VGG16").split(",")

os.makedirs(OUT, exist_ok=True)

gpus = tf.config.list_physical_devices("GPU")
for g in gpus:
    try:
        tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass
print("GPUs:", [g.name for g in gpus], flush=True)
print("TF:", tf.__version__, flush=True)


def make_datasets():
    common = dict(
        directory=DATA_DIR,
        validation_split=VAL_SPLIT,
        seed=SEED,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH,
        label_mode="int",
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(subset="training", **common)
    temp_ds = tf.keras.utils.image_dataset_from_directory(subset="validation", **common)
    class_names = train_ds.class_names
    n_temp = tf.data.experimental.cardinality(temp_ds).numpy()
    n_val = max(1, n_temp // 2)
    val_ds = temp_ds.take(n_val)
    test_ds = temp_ds.skip(n_val)
    train_ds = train_ds.cache().shuffle(1000, seed=SEED).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.cache().prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds, test_ds, class_names


def build_model(name, num_classes, augmentation):
    if name == "MobileNetV2":
        base = applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
        preprocess = applications.mobilenet_v2.preprocess_input
    elif name == "EfficientNetB0":
        base = applications.EfficientNetB0(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False,
                                           weights="imagenet")
        # EfficientNetB0 в Keras 3 уже содержит Rescaling и Normalization,
        # поэтому дополнительная предобработка не требуется.
        preprocess = None
    elif name == "VGG16":
        base = applications.VGG16(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
        preprocess = applications.vgg16.preprocess_input
    else:
        raise ValueError(name)

    base.trainable = False
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    x = augmentation(inputs)
    if preprocess is not None:
        x = layers.Lambda(preprocess, name="preprocess")(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.25, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classifier")(x)
    model = models.Model(inputs, outputs, name=name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base


def plot_history(hist, name):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(hist["accuracy"], label="обучающая")
    axes[0].plot(hist["val_accuracy"], label="валидационная")
    axes[0].set_title("Точность")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(hist["loss"], label="обучающая")
    axes[1].plot(hist["val_loss"], label="валидационная")
    axes[1].set_title("Потери")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.suptitle(f"Обучение {name}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"history_{name}.png"), dpi=200)
    plt.close(fig)


def plot_confusion(cm, class_names, name):
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names))); ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(["съедобные", "ядовитые"]); ax.set_yticklabels(["съедобные", "ядовитые"])
    ax.set_xlabel("Предсказанный класс"); ax.set_ylabel("Истинный класс")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"confusion_{name}.png"), dpi=200)
    plt.close(fig)


def plot_predictions(images, y_true, y_prob, class_names, name):
    n = min(8, len(images))
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.5))
    axes = axes.ravel()
    for i in range(n):
        ax = axes[i]
        ax.imshow(images[i].astype("uint8"))
        pred = int(np.argmax(y_prob[i]))
        conf = float(np.max(y_prob[i]))
        true = int(y_true[i])
        ok = pred == true
        ax.set_title(f"истина: {'съед.' if true == 0 else 'яд.'}\n"
                     f"прогноз: {'съед.' if pred == 0 else 'яд.'} ({conf:.2f})",
                     color="green" if ok else "red", fontsize=9)
        ax.axis("off")
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"predictions_{name}.png"), dpi=200)
    plt.close(fig)


def main():
    train_ds, val_ds, test_ds, class_names = make_datasets()
    print("classes:", class_names, flush=True)
    y_train = np.concatenate([y.numpy() for _, y in train_ds], axis=0)
    counts = np.bincount(y_train, minlength=len(class_names))
    class_weight = {i: float(len(y_train) / (len(class_names) * counts[i])) for i in range(len(class_names))}
    print("train counts:", counts.tolist(), "class_weight:", class_weight, flush=True)
    print("batches:", len(train_ds), len(val_ds), len(test_ds), flush=True)

    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.10),
    ], name="augmentation")

    summary = []
    histories = {}
    for name in MODELS:
        print("\n" + "=" * 60 + f"\n{name}\n" + "=" * 60, flush=True)
        tf.keras.backend.clear_session()
        model, base = build_model(name, len(class_names), augmentation)
        n_params = int(model.count_params())
        n_trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
        print(f"params: {n_params:,}, trainable: {n_trainable:,}", flush=True)

        cb = [
            callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6, verbose=1),
        ]
        t0 = time.time()
        history = model.fit(
            train_ds, validation_data=val_ds, epochs=EPOCHS,
            class_weight=class_weight, callbacks=cb, verbose=2,
        )
        train_time = time.time() - t0
        hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
        histories[name] = hist
        plot_history(hist, name)

        test_loss, test_acc = model.evaluate(test_ds, verbose=0)
        y_prob = model.predict(test_ds, verbose=0)
        y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
        y_pred = np.argmax(y_prob, axis=1)
        test_auc = float(roc_auc_score(y_true, y_prob[:, 1]))
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
        per_class = {}
        for i, cname in enumerate(class_names):
            mask = y_true == i
            per_class[cname] = float(accuracy_score(y_true[mask], y_pred[mask])) if mask.any() else 0.0
        plot_confusion(cm, class_names, name)

        images, labels = next(iter(test_ds))
        plot_predictions(images.numpy(), labels.numpy(), y_prob[:len(labels)], class_names, name)

        weights_path = os.path.join(OUT, f"weights_{name}.weights.h5")
        model.save_weights(weights_path)
        size_mb = os.path.getsize(weights_path) / (1024 * 1024)

        row = {
            "model": name,
            "params": n_params,
            "trainable_params": n_trainable,
            "epochs_run": len(hist["loss"]),
            "best_val_accuracy": float(max(hist["val_accuracy"])),
            "best_val_loss": float(min(hist["val_loss"])),
            "test_accuracy": float(test_acc),
            "test_loss": float(test_loss),
            "test_auc": float(test_auc),
            "train_time_sec": round(train_time, 2),
            "weights_mb": round(size_mb, 2),
            "per_class_accuracy": per_class,
            "confusion_matrix": cm.tolist(),
        }
        summary.append(row)
        with open(os.path.join(OUT, f"classification_report_{name}.txt"), "w", encoding="utf-8") as f:
            f.write(report)
        with open(os.path.join(OUT, f"history_{name}.json"), "w", encoding="utf-8") as f:
            json.dump(hist, f, ensure_ascii=False, indent=2)
        print(report, flush=True)
        print(json.dumps(row, ensure_ascii=False, indent=2), flush=True)

    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "params", "trainable_params", "epochs_run",
                                               "best_val_accuracy", "best_val_loss", "test_accuracy",
                                               "test_loss", "test_auc", "train_time_sec", "weights_mb"])
        writer.writeheader()
        for row in summary:
            writer.writerow({k: row[k] for k in writer.fieldnames})

    # combined comparison chart
    fig, ax = plt.subplots(figsize=(7, 4))
    names = [r["model"] for r in summary]
    vals = [r["test_accuracy"] * 100 for r in summary]
    bars = ax.bar(names, vals, color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_ylabel("Точность на тесте, %")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "comparison_accuracy.png"), dpi=200)
    plt.close(fig)
    print("DONE", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
