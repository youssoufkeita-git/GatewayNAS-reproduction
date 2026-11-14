# Entrainement 100 % papier (Garavagno et al., IEEE IoT J., vol. 12, no. 21, 2025), images ou series temporelles.
#   images : python train.py image K C DOSSIER_TRAIN LARGEUR_HAUTEUR      (100 epochs)
#   series : python train.py ts    K C DOSSIER_NPY                        (500 epochs)
# Papier : preprocessing min-max -> base (UNE convolution) -> c cellules (max pool, conv, batch norm, ReLU,
#   n_c = n_{c-1} + 2^(1-c) n_{c-1}, n_0 = k) -> global average pooling -> dense softmax ; noyaux 3x3 (images).
# Entrainement : validation 10 %, batch 128, lr 1e-2, Adam, checkpoint sur val_accuracy, flips horizontaux
#   + rotations [-(2/5)pi ; (2/5)pi] (images). Non precise par le papier (pris du code) : graine 11, noyaux (1,3)
#   et pooling (1,2) pour les series, valeurs par defaut de Keras.
import sys, time, math
import numpy as np, tensorflow as tf
L = tf.keras.layers

KIND, K, C, DATA = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
BATCH, LR, VAL, SEED = 128, 1e-2, 0.1, 11
EPOCHS = 100 if KIND == "image" else 500

if KIND == "image":
    S = int(sys.argv[5]); SIZE = (S, S)
    def load(subset):
        return tf.keras.utils.image_dataset_from_directory(DATA, labels="inferred", label_mode="categorical", color_mode="rgb",
            batch_size=BATCH, image_size=SIZE, shuffle=True, seed=SEED, validation_split=VAL, subset=subset)
    train_ds, val_ds = load("training"), load("validation")
    n_classes = len(train_ds.class_names)
    aug = tf.keras.Sequential([L.RandomFlip("horizontal"), L.RandomRotation(0.2)])   # 0.2 x 2pi = 2/5 pi
    train_ds = train_ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    inp = tf.keras.Input(shape=SIZE + (3,))
    x = L.Rescaling(1.0 / 255)(inp)                              # min-max, pixels 0-255 -> 0-1
    ksz, pool = (3, 3), (2, 2)
else:
    x_all, y_all = np.load(f"{DATA}/x_train.npy").astype("float32"), np.load(f"{DATA}/y_train.npy").astype("float32")
    idx = np.random.RandomState(SEED).permutation(len(x_all)); nval = int(round(VAL * len(x_all)))
    xv, yv, xt, yt = x_all[idx[:nval]], y_all[idx[:nval]], x_all[idx[nval:]], y_all[idx[nval:]]
    train_ds = tf.data.Dataset.from_tensor_slices((xt, yt)).shuffle(1000, seed=SEED).batch(BATCH).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((xv, yv)).batch(BATCH).prefetch(tf.data.AUTOTUNE)
    n_classes = y_all.shape[1]
    lo, hi = float(xt.min()), float(xt.max())                    # min-max sur la plage du jeu d'entrainement
    inp = tf.keras.Input(shape=x_all.shape[1:])
    x = L.Rescaling(1.0 / (hi - lo), offset=-lo / (hi - lo))(inp)
    ksz, pool = (1, 3), (1, 2)

n = K
x = L.Conv2D(n, ksz, padding="same")(x)                          # cellule de base : UNE seule convolution
for i in range(1, C + 1):
    n = math.ceil(n + 2.0 ** (1 - i) * n)
    x = L.MaxPooling2D(pool, strides=pool, padding="valid")(x)
    x = L.Conv2D(n, ksz, padding="same")(x)
    x = L.BatchNormalization()(x)
    x = L.Activation("relu")(x)
x = L.GlobalAveragePooling2D()(x)
out = L.Dense(n_classes, activation="softmax")(x)
model = tf.keras.Model(inp, out)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LR), loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

best = 0.0
open("epochs_log.csv", "w").write("epoch,seconds,loss,accuracy,val_loss,val_accuracy\n")
for e in range(EPOCHS):
    t0 = time.time()
    h = model.fit(train_ds, epochs=1, validation_data=val_ds, verbose=2).history
    if h["val_accuracy"][0] > best:
        best = h["val_accuracy"][0]; model.save("best_model.keras")
    open("epochs_log.csv", "a").write(f"{e+1},{time.time()-t0:.1f},{h['loss'][0]:.5f},{h['accuracy'][0]:.5f},{h['val_loss'][0]:.5f},{h['val_accuracy'][0]:.5f}\n")
    print(f"epoch {e+1}/{EPOCHS} val_accuracy={h['val_accuracy'][0]:.4f} best={best:.4f}", flush=True)
print("TERMINE. best_model.keras, val_accuracy =", best)
