# CWRU (serie temporelle) : entrainement 100 % papier AVEC quantization aware training (QAT), puis conversion int8 et test.
# Papier (Sec. V-E) : "Both QAT and PTQ are utilized to obtain 8-bit quantized models".
# Usage : python train_qat_ts.py K C DOSSIER_NPY       ex : python train_qat_ts.py 6 4 .../CWRU_unnormalized_backup
# Identique a train.py (mode ts) sauf : les couches (hors cellule de pretraitement min-max) sont enveloppees pour la QAT
# avec tensorflow_model_optimization avant la compilation. Les poids du meilleur epoch (val_accuracy) sont conserves.
import sys, time, math
import numpy as np, tensorflow as tf
import tensorflow_model_optimization as tfmot
L = tf.keras.layers
K, C, DATA = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
BATCH, LR, VAL, SEED, EPOCHS = 128, 1e-2, 0.1, 11, 500

x_all, y_all = np.load(f"{DATA}/x_train.npy").astype("float32"), np.load(f"{DATA}/y_train.npy").astype("float32")
xte, yte = np.load(f"{DATA}/x_test.npy").astype("float32"), np.load(f"{DATA}/y_test.npy")
idx = np.random.RandomState(SEED).permutation(len(x_all)); nval = int(round(VAL * len(x_all)))
xv, yv, xt, yt = x_all[idx[:nval]], y_all[idx[:nval]], x_all[idx[nval:]], y_all[idx[nval:]]
train_ds = tf.data.Dataset.from_tensor_slices((xt, yt)).shuffle(1000, seed=SEED).batch(BATCH).prefetch(tf.data.AUTOTUNE)
val_ds = tf.data.Dataset.from_tensor_slices((xv, yv)).batch(BATCH).prefetch(tf.data.AUTOTUNE)
n_classes = y_all.shape[1]
lo, hi = float(xt.min()), float(xt.max())

inp = tf.keras.Input(shape=x_all.shape[1:])
x = L.Rescaling(1.0 / (hi - lo), offset=-lo / (hi - lo))(inp)     # min-max (non quantifie par la QAT)
ksz, pool, n = (1, 3), (1, 2), K
x = L.Conv2D(n, ksz, padding="same")(x)                           # cellule de base : une seule convolution
for i in range(1, C + 1):
    n = math.ceil(n + 2.0 ** (1 - i) * n)
    x = L.MaxPooling2D(pool, strides=pool, padding="valid")(x)
    x = L.Conv2D(n, ksz, padding="same")(x)
    x = L.BatchNormalization()(x)
    x = L.Activation("relu")(x)
x = L.GlobalAveragePooling2D()(x)
out = L.Dense(n_classes, activation="softmax")(x)
base = tf.keras.Model(inp, out)

annotate = lambda l: l if isinstance(l, (L.Rescaling, L.InputLayer)) else tfmot.quantization.keras.quantize_annotate_layer(l)
model = tfmot.quantization.keras.quantize_apply(tf.keras.models.clone_model(base, clone_function=annotate))
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LR), loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

best, best_w = 0.0, None
open("epochs_log.csv", "w").write("epoch,seconds,loss,accuracy,val_loss,val_accuracy\n")
for e in range(EPOCHS):
    t0 = time.time()
    h = model.fit(train_ds, epochs=1, validation_data=val_ds, verbose=0).history
    if h["val_accuracy"][0] > best:
        best, best_w = h["val_accuracy"][0], model.get_weights()
    open("epochs_log.csv", "a").write(f"{e+1},{time.time()-t0:.1f},{h['loss'][0]:.5f},{h['accuracy'][0]:.5f},{h['val_loss'][0]:.5f},{h['val_accuracy'][0]:.5f}\n")
    if (e + 1) % 10 == 0: print(f"epoch {e+1}/{EPOCHS} val_accuracy={h['val_accuracy'][0]:.4f} best={best:.4f}", flush=True)
model.set_weights(best_w)
print("TERMINE QAT. val_accuracy =", best)

conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = lambda: ([x_all[i:i+1]] for i in np.random.RandomState(SEED).permutation(len(x_all))[:150])
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.uint8
conv.inference_output_type = tf.uint8
open("model_qat_int8.tflite", "wb").write(conv.convert())

it = tf.lite.Interpreter("model_qat_int8.tflite"); it.allocate_tensors()
i, o = it.get_input_details()[0], it.get_output_details()[0]
s, zp = i["quantization"]
for name, rnd in (("troncature (code officiel)", False), ("arrondi", True)):
    ok = 0
    for k in range(len(xte)):
        v = xte[k:k+1] / s + zp
        it.set_tensor(i["index"], tf.cast(tf.round(v) if rnd else v, tf.uint8)); it.invoke()
        ok += int(yte[k].argmax() == it.get_tensor(o["index"]).argmax())
    print(f"TEST int8 QAT, {name} : {ok}/{len(xte)} = {100*ok/len(xte):.2f} %")
