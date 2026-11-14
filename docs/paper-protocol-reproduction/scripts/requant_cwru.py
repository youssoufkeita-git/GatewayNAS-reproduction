# Re-quantification int8 d'un run CWRU deja entraine (aucun reentrainement), avec 150 echantillons de calibration
# tires AU HASARD dans le jeu d'entrainement (le code officiel melange le jeu avant de prendre 150 echantillons).
# Usage (dans le dossier du run) : python requant_cwru.py DOSSIER_NPY
import sys, numpy as np, tensorflow as tf
D = sys.argv[1]
model = tf.keras.models.load_model("best_model.keras")
xtr = np.load(f"{D}/x_train.npy").astype("float32")
xte, yte = np.load(f"{D}/x_test.npy").astype("float32"), np.load(f"{D}/y_test.npy")
idx = np.random.RandomState(11).permutation(len(xtr))[:150]
conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = lambda: ([xtr[i:i+1]] for i in idx)
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.uint8
conv.inference_output_type = tf.uint8
open("model_int8.tflite", "wb").write(conv.convert())
it = tf.lite.Interpreter("model_int8.tflite"); it.allocate_tensors()
i, o = it.get_input_details()[0], it.get_output_details()[0]
scale, zp = i["quantization"]
ok = okf = 0
for k in range(len(xte)):
    x, y = xte[k:k+1], yte[k:k+1]
    it.set_tensor(i["index"], tf.cast(x / scale + zp, tf.uint8)); it.invoke()
    ok += int(y.argmax() == it.get_tensor(o["index"]).argmax())
    okf += int(y.argmax() == model(x, training=False).numpy().argmax())
n = len(xte)
print(f"TEST int8  : {ok}/{n} = {100*ok/n:.2f} %")
print(f"TEST float : {okf}/{n} = {100*okf/n:.2f} %")
