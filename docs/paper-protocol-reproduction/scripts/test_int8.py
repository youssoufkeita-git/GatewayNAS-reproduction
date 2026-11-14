# Quantification entiere 8 bits (PTQ, 150 echantillons d'entrainement) puis test du modele quantifie ET du modele float.
#   images : python test_int8.py image DOSSIER_TRAIN DOSSIER_TEST LARGEUR_HAUTEUR
#   series : python test_int8.py ts    DOSSIER_NPY
import sys, numpy as np, tensorflow as tf
KIND = sys.argv[1]
model = tf.keras.models.load_model("best_model.keras")
if KIND == "image":
    TRAIN, TEST, S = sys.argv[2], sys.argv[3], int(sys.argv[4]); SIZE = (S, S)
    tr = tf.keras.utils.image_dataset_from_directory(TRAIN, label_mode="categorical", color_mode="rgb", batch_size=1,
            image_size=SIZE, shuffle=True, seed=11, validation_split=0.1, subset="training")
    rep = lambda: ([tf.cast(x, tf.float32)] for x, _ in tr.take(150))
    te = tf.keras.utils.image_dataset_from_directory(TEST, label_mode="categorical", color_mode="rgb", batch_size=1,
            image_size=SIZE, shuffle=False)
    samples = ((x.numpy(), y.numpy()) for x, y in te)
    n_test = None
else:
    D = sys.argv[2]
    xtr = np.load(f"{D}/x_train.npy").astype("float32")
    rep = lambda: ([xtr[i:i+1]] for i in range(min(150, len(xtr))))
    xte, yte = np.load(f"{D}/x_test.npy").astype("float32"), np.load(f"{D}/y_test.npy")
    samples = ((xte[i:i+1], yte[i:i+1]) for i in range(len(xte)))

conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.uint8
conv.inference_output_type = tf.uint8
open("model_int8.tflite", "wb").write(conv.convert())

it = tf.lite.Interpreter("model_int8.tflite"); it.allocate_tensors()
i, o = it.get_input_details()[0], it.get_output_details()[0]
scale, zp = i["quantization"]
ok = okf = n = 0
for x, y in samples:
    it.set_tensor(i["index"], tf.cast(x / scale + zp, tf.uint8)); it.invoke()
    ok += int(y.argmax() == it.get_tensor(o["index"]).argmax())
    okf += int(y.argmax() == model(x, training=False).numpy().argmax()); n += 1
print(f"TEST int8  : {ok}/{n} = {100*ok/n:.2f} %")
print(f"TEST float : {okf}/{n} = {100*okf/n:.2f} %")
