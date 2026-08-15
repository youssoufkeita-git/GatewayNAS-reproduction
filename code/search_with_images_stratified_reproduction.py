from GatewayNAS import GatewayNAS

input_shape = (50, 50, 3)

#Each dataset must comply with the following structure
#main_directory/
#...class_a/
#......a_image_1.jpg
#......a_image_2.jpg
#...class_b/
#......b_image_1.jpg
#......b_image_2.jpg
path_to_training_set = '/mnt/c/Research/datasets/visual_wake_words_full/maxi_train'
val_split = 0.3
path_to_test_set = '/mnt/c/Research/datasets/visual_wake_words_full/mini_val'

#whether or not to cache datasets in memory
#if the dataset cannot fit in the main memory, the application will crash
cache = False

#target: STM32L010RBT6
#75 CoreMark, 20 kiB RAM, 128 kiB Flash
#ram_upper_bound = 20480
#flash_upper_bound = 131072
#MACC_upper_bound = 750000 #CoreMark * 1e4

#target: STM32U083RCT6
#134 CoreMark, 32 kiB RAM, 256 kiB Flash
#ram_upper_bound = 32768
#flash_upper_bound = 262144
#MACC_upper_bound = 1340000 #CoreMark * 1e4

#target: STM32L412KB
#274 CoreMark, 40 kiB RAM, 128 kiB Flash
ram_upper_bound = 40960
flash_upper_bound = 131072
MACC_upper_bound = 2740000 #CoreMark * 1e4

peak_power_consumption = 2.8 #W - Watt

time_budget = 60 * 60 * 60 * 6 #s - seconds
energy_budget = time_budget * peak_power_consumption  #Ws - Watt second

gatewayNAS = GatewayNAS(ram_upper_bound, flash_upper_bound, MACC_upper_bound, peak_power_consumption, energy_budget, time_budget, path_to_images=path_to_training_set, val_split=val_split, cache=cache, input_shape=input_shape)

gatewayNAS.search()
gatewayNAS.train_resulting_architecture(16, 0.01, 100)
gatewayNAS.test_tflite_model(path_to_test_set)
