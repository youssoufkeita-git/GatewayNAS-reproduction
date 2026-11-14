# Images : entrainement 100 % papier AVEC quantization aware training (QAT), puis conversion int8 et test.
# Usage : python train_qat_img.py K C DOSSIER_TRAIN DOSSIER_TEST LARGEUR_HAUTEUR
# Identique a train.py (mode image) sauf : les couches (hors cellule de pretraitement min-max) sont enveloppees pour la QAT
# avec tensorflow_model_optimization avant la compilation. Les poids du meilleur epoch (val_accuracy) sont conserves.
import sys, time, math
import numpy as np, tensorflow as tf
import tensorflow_model_optimization as tfmot
L = tf.keras.layers
K, C, TRAIN, TEST, S = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5])
SIZE, BATCH, LR, VAL, SEED, EPOCHS = (S, S), 128, 1e-2, 0.1, 11, 100

def load(subset, batch=BATCH, shuffle=True):
    return tf.keras.utils.image_dataset_from_directory(TRAIN, labels="inferred", label_mode="categorical", color_mode="rgb",
        batch_size=batch, image_size=SIZE, shuffle=shuffle, seed=SEED, validation_split=VAL, subset=subset)
train_ds, val_ds = load("training"), load("validation")
n_classes = len(train_ds.class_names)
aug = tf.keras.Sequential([L.RandomFlip("horizontal"), L.RandomRotation(0.2)])      # 0.2 x 2pi = 2/5 pi
train_ds = train_ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

inp = tf.keras.Input(shape=SIZE + (3,))
x = L.Rescaling(1.0 / 255)(inp)                                  # min-max (non quantifie par la QAT)
ksz, pool, n = (3, 3), (2, 2), K
x = L.Conv2D(n, ksz, padding="same")(x)                          # cellule de base : une seule convolution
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

best, best_w = 0.0, None
open("epochs_log.csv", "w").write("epoch,seconds,loss,accuracy,val_loss,val_accuracy\n")
for e in range(EPOCHS):
    t0 = time.time()
    h = model.fit(train_ds, epochs=1, validation_data=val_ds, verbose=0).history
    if h["val_accuracy"][0] > best:
        best, best_w = h["val_accuracy"][0], model.get_weights()
    open("epochs_log.csv", "a").write(f"{e+1},{time.time()-t0:.1f},{h['loss'][0]:.5f},{h['accuracy'][0]:.5f},{h['val_loss'][0]:.5f},{h['val_accuracy'][0]:.5f}\n")
    print(f"epoch {e+1}/{EPOCHS} val_accuracy={h['val_accuracy'][0]:.4f} best={best:.4f}", flush=True)
model.set_weights(best_w)
print("TERMINE QAT. val_accuracy =", best)

cal = load("training", batch=1)
conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = lambda: ([tf.cast(xx, tf.float32)] for xx, _ in cal.take(150))
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.uint8
conv.inference_output_type = tf.uint8
open("model_qat_int8.tflite", "wb").write(conv.convert())

te = tf.keras.utils.image_dataset_from_directory(TEST, label_mode="categorical", color_mode="rgb", batch_size=1, image_size=SIZE, shuffle=False)
it = tf.lite.Interpreter("model_qat_int8.tflite"); it.allocate_tensors()
i, o = it.get_input_details()[0], it.get_output_details()[0]
sc, zp = i["quantization"]
ok_t = ok_r = n_t = 0
for xx, yy in te:
    v = xx / sc + zp
    for rnd in (False, True):
        it.set_tensor(i["index"], tf.cast(tf.round(v) if rnd else v, tf.uint8)); it.invoke()
        hit = int(yy.numpy().argmax() == it.get_tensor(o["index"]).argmax())
        if rnd: ok_r += hit
        else: ok_t += hit
    n_t += 1
print(f"TEST int8 QAT, troncature (code officiel) : {ok_t}/{n_t} = {100*ok_t/n_t:.2f} %")
print(f"TEST int8 QAT, arrondi : {ok_r}/{n_t} = {100*ok_r/n_t:.2f} %")
