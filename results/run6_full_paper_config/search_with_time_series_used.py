from GatewayNAS import GatewayNAS
import numpy as np

#load_dataset
#input data should be in the shape (batch_size, 1, n_samples, n_channels)
x_train = np.load("../datasets/CWRU/x_train.npy")
y_train = np.load("../datasets/CWRU/y_train.npy")

x_test = np.load("../datasets/CWRU/x_test.npy")
y_test = np.load("../datasets/CWRU/y_test.npy")

val_split=0.1

#whether or not to cache datasets in memory
#if the dataset cannot fit in the main memory, the application will crash
cache = True

#target: STM32L010RBT6
#75 CoreMark, 20 kiB RAM, 128 kiB Flash
ram_upper_bound = 20480
flash_upper_bound = 131072
MACC_upper_bound = 750000 #CoreMark * 1e4

#target: STM32U083RCT6
#134 CoreMark, 240 kiB RAM, 256 kiB Flash
#ram_upper_bound = 40960
#flash_upper_bound = 262144
#MACC_upper_bound = 1340000 #CoreMark * 1e4

#target: STM32L412KB
#274 CoreMark, 40 kiB RAM, 128 kiB Flash
#ram_upper_bound = 40960
#flash_upper_bound = 131072
#MACC_upper_bound = 2740000 #CoreMark * 1e4

peak_power_consumption = 2.8 #W - Watt

time_budget = 60 * 60 * 60 #s - seconds
energy_budget = time_budget * peak_power_consumption  #Ws - Watt second

gatewayNAS = GatewayNAS(ram_upper_bound, flash_upper_bound, MACC_upper_bound, peak_power_consumption, energy_budget, time_budget, x_train, y_train, val_split=val_split, cache=cache)

gatewayNAS.search()
gatewayNAS.train_resulting_architecture(128, 0.01, 500)
gatewayNAS.test_tflite_model(x=x_test, y=y_test)
