# Diagnostic : quelle etape de la quantification int8 fait chuter la precision sur CWRU ? (aucun reentrainement)
# Usage (dans le dossier d'un run) : python diag_cwru.py DOSSIER_NPY
import sys, numpy as np, tensorflow as tf
D = sys.argv[1]
model = tf.keras.models.load_model("best_model.keras")
xtr = np.load(f"{D}/x_train.npy").astype("float32")
xte, yte = np.load(f"{D}/x_test.npy").astype("float32"), np.load(f"{D}/y_test.npy")
perm = np.random.RandomState(11).permutation(len(xtr))

def quant(ncal, int_io):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([xtr[i:i+1]] for i in perm[:ncal])
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    if int_io:
        conv.inference_input_type = tf.uint8; conv.inference_output_type = tf.uint8
    return conv.convert()

def test(tfl, int_io, rounding):
    it = tf.lite.Interpreter(model_content=tfl); it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    s, zp = i["quantization"]; ok = 0
    for k in range(len(xte)):
        x = xte[k:k+1]
        if int_io:
            v = x / s + zp
            v = tf.cast(tf.round(v) if rounding else v, tf.uint8)
        else:
            v = x
        it.set_tensor(i["index"], v); it.invoke()
        ok += int(yte[k].argmax() == it.get_tensor(o["index"]).argmax())
    return 100 * ok / len(xte)

print("entree uint8, troncature, 150 echantillons (= run_all) :", round(test(quant(150, True), True, False), 2))
print("entree uint8, ARRONDI,    150 echantillons             :", round(test(quant(150, True), True, True), 2))
print("entree uint8, ARRONDI,    tous les 950 echantillons    :", round(test(quant(950, True), True, True), 2))
print("entree FLOAT32 (reste int8 a l'interieur), 150 ech.    :", round(test(quant(150, False), False, False), 2))
