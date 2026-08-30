from tensorflow_model_optimization.python.core.keras.compat import keras
from multiprocessing import Process, Queue, Event
import tensorflow_model_optimization as tfmot
import tensorflow as tf
import numpy as np
import subprocess
import datetime
import json
import time
import os
import re

class GatewayNAS :
    def __init__(self, max_ram, max_flash, max_macc, peak_power_consumption, energy_budget, time_budget, x=None, y=None, path_to_images=None, val_split=0.1, cache=False, input_shape=(50,50,3)) :
        self.start_time = datetime.datetime.now()

        self.architecture_data_dtype = [('k', np.uint64), ('c', np.uint64), ('macc', np.int64)]
        self.search_learning_rate = 0.001
        self.search_batch_size = 16
        self.epochs_to_evaluate = 50

        self.max_ram = max_ram
        self.max_flash = max_flash
        self.max_macc = max_macc
        self.peak_power_consumption = peak_power_consumption
        self.energy_budget = energy_budget
        self.time_budget = time_budget
        self.x = x
        self.y = y
        self.path_to_images = path_to_images
        self.val_split = val_split
        self.cache = cache
        self.input_shape = input_shape if not path_to_images==None else x.shape[1:]

        self.num_classes = len(next(os.walk(path_to_images))[1]) if not path_to_images==None else y.shape[1]
        # PATCHED (v4): TWO separate stratified splits computed ONCE
        # here, matching the paper's Section V.D text which specifies
        # DIFFERENT validation splits for the two phases: 30% during
        # search, 10% (= val_split arg) during final training. The
        # unpatched code (and the earlier v3 patch) used a SINGLE
        # val_split reused for both phases -- this discrepancy was
        # identified via pipeline audit and is tested here for the
        # first time (Run 6).
        if path_to_images is None and y is not None :
            def _stratified_split(y_data, split_fraction, seed) :
                labels_ = np.argmax(y_data, axis=1)
                classes_ = np.unique(labels_)
                rng_ = np.random.default_rng(seed=seed)
                class_indices_ = {}
                for class_idx_ in classes_ :
                    idx_ = np.where(labels_ == class_idx_)[0]
                    rng_.shuffle(idx_)
                    class_indices_[class_idx_] = idx_
                n_total_ = len(labels_)
                desired_val_total_ = int(round(n_total_ * split_fraction))
                base_val_counts_ = {c: len(class_indices_[c]) * split_fraction for c in classes_}
                floor_val_counts_ = {c: int(np.floor(base_val_counts_[c])) for c in classes_}
                remainder_ = desired_val_total_ - sum(floor_val_counts_.values())
                fractional_parts_ = sorted(
                    classes_,
                    key=lambda c: (base_val_counts_[c] - floor_val_counts_[c]),
                    reverse=True
                )
                final_val_counts_ = dict(floor_val_counts_)
                for c in fractional_parts_[:max(remainder_, 0)] :
                    final_val_counts_[c] += 1
                train_idx_, val_idx_ = [], []
                for class_idx_ in classes_ :
                    idx_ = class_indices_[class_idx_]
                    n_val_ = final_val_counts_[class_idx_]
                    val_idx_.extend(idx_[:n_val_])
                    train_idx_.extend(idx_[n_val_:])
                train_idx_ = np.array(train_idx_)
                val_idx_ = np.array(val_idx_)
                rng_.shuffle(train_idx_)
                rng_.shuffle(val_idx_)
                return train_idx_, val_idx_

            # Search phase: 30% validation split, per paper Section V.D
            self.search_train_idx, self.search_val_idx = _stratified_split(y, 0.30, seed=42)
            # Final training phase: val_split (constructor arg, default
            # 0.1 = 10%, matching the paper's final-training value)
            self.final_train_idx, self.final_val_idx = _stratified_split(y, val_split, seed=43)
        
    # k number of kernels of the first convolutional layer
    # c number of cells added upon the first convolutional layer
    # pre-processing pipeline not included in MACC computation
    def model(self, k, c) :
        kernel_size = (3,3) if not self.path_to_images==None else (1,3)
        pool_size = (2,2) if not self.path_to_images==None else (1,2)
        pool_strides = (2,2) if not self.path_to_images==None else (1,2)

        number_of_cells_limited = False
        macc = 0

        inputs = keras.Input(shape=self.input_shape)

        #convolutional base
        n = k
        multiplier = 2

        #first convolutional layer
        c_in = self.input_shape[2]
        x = keras.layers.Conv2D(n, kernel_size, padding='same')(inputs)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Activation('relu')(x)
        macc = macc + (c_in * kernel_size[0] * kernel_size[1] * x.shape[1] * x.shape[2] * x.shape[3])
        
        #adding cells
        for i in range(1, c + 1) :
            if not self.path_to_images==None :
                if x.shape[1] <= 1 or x.shape[2] <= 1 :
                    number_of_cells_limited = True
                    break
            else :
                if x.shape[2] <= 1 :
                    number_of_cells_limited = True
                    break

            n = np.ceil(n * multiplier)
            multiplier = multiplier - 2**-i
            x = keras.layers.MaxPooling2D(pool_size=pool_size, strides=pool_strides, padding='valid')(x)
            c_in = x.shape[3]
            x = keras.layers.Conv2D(n, kernel_size, padding='same')(x)
            x = keras.layers.BatchNormalization()(x)
            x = keras.layers.Activation('relu')(x)
            macc = macc + (c_in * kernel_size[0] * kernel_size[1] * x.shape[1] * x.shape[2] * x.shape[3])

        #classifier
        x = keras.layers.GlobalAveragePooling2D()(x)
        outputs = keras.layers.Dense(self.num_classes, activation='softmax')(x)
        macc = macc + (x.shape[1] * outputs.shape[1])

        model = keras.Model(inputs=inputs, outputs=outputs)
        
        n_of_params = model.count_params()

        return model, macc, number_of_cells_limited, n_of_params
 
    def load_time_series(self, batch_size, cache) :
        x = tf.data.Dataset.from_tensor_slices((self.x, self.y))
        x = x.shuffle(1000).batch(batch_size)

        train_ds = x

        if self.cache :
            train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
        else :
            train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

        return train_ds

    def load_time_series_train_and_val(self, batch_size, cache, use_final_split=False) :
        # PATCHED (v4): selects the appropriate precomputed stratified
        # split depending on which phase is calling -- search phase uses
        # the 30% split, final training uses the val_split (10%) split,
        # per the paper's Section V.D text.
        if use_final_split :
            train_idx, val_idx = self.final_train_idx, self.final_val_idx
        else :
            train_idx, val_idx = self.search_train_idx, self.search_val_idx

        x_train, y_train = self.x[train_idx], self.y[train_idx]
        x_val, y_val = self.x[val_idx], self.y[val_idx]

        train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(1000).batch(batch_size)
        val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(batch_size)

        if self.cache :
            train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
            val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
        else :
            train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
            val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

        return train_ds, val_ds

    def get_color_mode(self) :
        if 3 == self.input_shape[2] :
            color_mode = 'rgb'
        elif 1 == self.input_shape[2] :
            color_mode = 'grayscale'
        return color_mode

    def load_images(self, batch_size, cache) :
        color_mode = self.get_color_mode()

        train_ds = tf.keras.utils.image_dataset_from_directory(
            directory= self.path_to_images,
            labels='inferred',
            label_mode='categorical',
            color_mode=color_mode,
            batch_size=batch_size,
            image_size=self.input_shape[0:2],
            shuffle=True
        )

        if cache :
            train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

        return train_ds

    def load_images_train_and_val(self, batch_size, cache) :
        color_mode = self.get_color_mode()

        train_ds = tf.keras.utils.image_dataset_from_directory(
            directory= self.path_to_images,
            labels='inferred',
            label_mode='categorical',
            color_mode=color_mode,
            batch_size=batch_size,
            image_size=self.input_shape[0:2],
            shuffle=True,
            seed=11,
            validation_split=self.val_split,
            subset='training'
        )

        validation_ds = tf.keras.utils.image_dataset_from_directory(
            directory= self.path_to_images,
            labels='inferred',
            label_mode='categorical',
            color_mode=color_mode,
            batch_size=batch_size,
            image_size=self.input_shape[0:2],
            shuffle=True,
            seed=11,
            validation_split=self.val_split,
            subset='validation'
        )
    
        if cache :
            train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
            validation_ds = validation_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

        return train_ds, validation_ds

    def load_training_set(self, batch_size=1, cache=False) :
        return self.load_images(batch_size, cache) if not self.path_to_images==None else self.load_time_series(batch_size, cache)

    def load_training_and_validation_sets(self, batch_size=1, cache=False, use_final_split=False) :
        return self.load_images_train_and_val(batch_size, cache) if not self.path_to_images==None else self.load_time_series_train_and_val(batch_size, cache, use_final_split=use_final_split)

    def compile_model(self, model, learning_rate=0.01):
         opt = tf.keras.optimizers.Adam(learning_rate=learning_rate)

         model.compile(optimizer=opt,
                loss='categorical_crossentropy',
                metrics=['accuracy'])
    
    def quantize_model(self, model, path_to_tflite_model, train_ds=None) :
        if train_ds == None :
            x = np.ones(self.input_shape)
            x = np.expand_dims(x, axis=0)
            y = np.ones((1, self.num_classes))
            train_ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(1)
            def representative_dataset():
                for data in train_ds.take(1) :
                    yield [tf.dtypes.cast(data[0], tf.float32)]
        else :
            def representative_dataset():
                for data in train_ds.rebatch(1).take(150) :
                    yield [tf.dtypes.cast(data[0], tf.float32)]

        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.uint8  # or tf.int8
        converter.inference_output_type = tf.uint8  # or tf.int8
        tflite_quant_model = converter.convert()

        with open(path_to_tflite_model, 'wb') as f:
            f.write(tflite_quant_model)

    def evaluate_flash_and_peak_ram_occupancy(self, model) :
        #it must be done after one epoch of training, at least
        path_to_tflite_model = 'temp.tflite'
        #quantize model to evaluate its peak RAM occupancy and its Flash occupancy
        self.quantize_model(model, path_to_tflite_model)

        #evaluate its peak RAM occupancy and its Flash occupancy using STMicroelectronics' script named "stm32tflm"
        #found inside the linux package of X-CUBE-AI at the following path:
        #"path/to/en.x-cube-ai-linux_v8.0.1/stm32ai-linux-8.0.1/linux/stm32tflm".
        #The package can be downloaded at https://www.st.com/en/embedded-software/x-cube-ai.html#get-software.
        proc = subprocess.Popen(["./stm32tflm", path_to_tflite_model], stdout=subprocess.PIPE)
        try:
            outs, errs = proc.communicate(timeout=15)
            flash, ram = re.findall(r'\d+', str(outs))
            os.remove(path_to_tflite_model)
        except subprocess.TimeoutExpired:
            proc.kill()
            outs, errs = proc.communicate()
            os.remove(path_to_tflite_model)
            print("stm32tflm error")
            exit()

        return int(flash), int(ram)
    
    def evaluate_params_of_architecture_process(self, q, k, c) :
        #mock dataset for evaluating flash and ram occupancy
        #no need to use GPU for such a small training
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        x = np.ones((self.search_batch_size, self.input_shape[0], self.input_shape[1], self.input_shape[2]))
        y = np.ones((self.search_batch_size, self.num_classes))
        train_ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(self.search_batch_size)
        model, macc, number_of_cells_limited, params = self.model(k, c)
        self.compile_model(model)
        model.fit(train_ds)
        flash, ram = self.evaluate_flash_and_peak_ram_occupancy(model)
        feasibility = macc <= self.max_macc and flash <= self.max_flash and ram <= self.max_ram and not number_of_cells_limited
        print("\n\n\n")
        print({'k': k,
            'c': c if not number_of_cells_limited else f"{c} (Not feasible)",
            'RAM': ram if ram <= self.max_ram else f"{ram} (Outside the upper bound of {ram - self.max_ram} Byte)",
            'Flash': flash if flash <= self.max_flash else f"{flash} (Outside the upper bound of {flash - self.max_flash} Byte)",
            'MACC': macc if macc <= self.max_macc else f"{macc} (Outside the upper bound of {macc - self.max_macc} MAC)",
            'params' : params})
        print("\n\n\n")
        q.put(params if True == feasibility else 0)

    def evaluate_params_of_architecture(self, k, c) :
        q = Queue()
        p = Process(target=self.evaluate_params_of_architecture_process, args=(q, k, c,))
        p.start()
        p.join()
        if q.empty() :
            #the machine was not able to train the architecture for one epoch
            params = 0
        else:
            params = q.get()
        return params
                
    def build_search_space(self) :
        k = 1
        c = 100
        
        self.search_space = list()
        self.architecture_with_max_params = (-1,-1)
        max_params = 0
        
        while (c > 0) :
            c = -1
            feasible = True
            while (feasible) :
                c = c + 1
                params = self.evaluate_params_of_architecture(k, c)
                feasible = True if params > 0 else False
                if feasible :
                    self.search_space.append((k,c))
                    if params > max_params :
                        max_params = params
                        self.architecture_with_max_params = (k,c)
            k = k + 1

        if len(self.search_space) == 0 :
            print("No feasible solution found")
            exit()
        else :
            print(f"{self.search_space}")
            print(f"len: {len(self.search_space)}")

        print(self.search_space)

    def evaluate_time_per_epoch_of_architecture_with_most_params_process(self, q) :
        print(f"\n\nk: {self.architecture_with_max_params[0]}, c: {self.architecture_with_max_params[1]}\n\n")
        largest_architecture = self.model(self.architecture_with_max_params[0], self.architecture_with_max_params[1])[0]
        self.compile_model(largest_architecture)
        train_ds, validation_ds = self.load_training_and_validation_sets(self.search_batch_size, cache=self.cache)
        largest_architecture.fit(train_ds, epochs=1, validation_data=validation_ds, validation_freq=1)
        q.put(" ")

    def evaluate_time_per_epoch_of_architecture_with_most_params(self) :
        start = datetime.datetime.now()
        q = Queue()
        p = Process(target=self.evaluate_time_per_epoch_of_architecture_with_most_params_process, args=(q,))
        p.start()
        p.join()
        q.get()
        time_per_epoch = (datetime.datetime.now() - start).total_seconds() 
        return time_per_epoch

    def limit_search_space_according_gateway_resources(self) :
        number_of_architectures_to_evaluate = 0
        esteemed_energy_cost = 0
        esteemed_time_cost = 0

        self.build_search_space()
        total_number_of_architectures = len(self.search_space)

        time_per_epoch = self.evaluate_time_per_epoch_of_architecture_with_most_params()
        energy_per_epoch = self.peak_power_consumption * time_per_epoch

        elapsed_time = (datetime.datetime.now() - self.start_time).total_seconds()
        
        updated_energy_budget = self.energy_budget - self.peak_power_consumption * elapsed_time
        updated_time_budget = self.time_budget - elapsed_time

        while esteemed_energy_cost < updated_energy_budget and esteemed_time_cost < updated_time_budget and number_of_architectures_to_evaluate < total_number_of_architectures :
            number_of_architectures_to_evaluate += 1
            esteemed_energy_cost = self.epochs_to_evaluate * energy_per_epoch * number_of_architectures_to_evaluate
            esteemed_time_cost = self.epochs_to_evaluate * time_per_epoch * number_of_architectures_to_evaluate
            print(f"Esteemed energy cost: {esteemed_energy_cost}, Updated energy budget: {updated_energy_budget}")
            print(f"Esteemed time cost: {esteemed_time_cost}, Updated time budget: {updated_time_budget}")

        number_of_architectures_to_evaluate -= 1

        print(f"\n\nNumber of architectures to evaluate: {number_of_architectures_to_evaluate}\n\n")
        self.number_of_architectures_to_evaluate = number_of_architectures_to_evaluate
        
        if len(self.search_space) > self.number_of_architectures_to_evaluate :
            for i in range(len(self.search_space) - self.number_of_architectures_to_evaluate) :
                self.search_space.pop()
        print(f"Trimmered search space: {self.search_space}")
        print(f"len: {len(self.search_space)}")

    def evaluate_architecture_process(self, q, k, c) : 
        train_ds, validation_ds = self.load_training_and_validation_sets(self.search_batch_size, cache=self.cache)
        model = self.model(k, c)[0]
        model = tfmot.quantization.keras.quantize_model(model)
        self.compile_model(model, self.search_learning_rate)
        max_val_acc = 0
        #hist = model.fit(train_ds, epochs=self.epochs_to_evaluate, validation_data=validation_ds, validation_freq=1)
        for i in range(self.epochs_to_evaluate) :
            hist = model.fit(train_ds, epochs=1, validation_data=validation_ds, validation_freq=1)
            if hist.history['val_accuracy'][0] > max_val_acc :
                max_val_acc = hist.history['val_accuracy'][0]
        q.put(np.around(max_val_acc, decimals=3))

    def evaluate_architecture(self, k, c) :
        q = Queue()
        p = Process(target=self.evaluate_architecture_process, args=(q, k, c,))
        p.start()
        p.join()
        max_val_acc = q.get()
        print(f"\n\n\nk: {k}, c: {c}, max val acc: {max_val_acc}\n\n\n")
        return max_val_acc

    def search_process(self, ) :
        self.limit_search_space_according_gateway_resources()

        k = 1
        c = 0
        with open('resulting_architecture.json', 'w') as fp:
            json.dump({'k': k, 'c': c}, fp)

        beta = 0
        gamma = 0 
        
        _k = 1
        max_val_acc = -1

        while 0 < int(np.floor(2**-beta*k)) :
            _c = 0
            max_val_acc_increment = False
            while (_k, _c) in self.search_space :
                _max_val_acc = self.evaluate_architecture(_k, _c)
                if _max_val_acc > max_val_acc :
                    max_val_acc = _max_val_acc
                    max_val_acc_increment = True
                    with open('new_resulting_architecture.json', 'w') as fp :
                        json.dump({'k':_k, 'c': _c}, fp)
                    #so that the file resulting_architecture does not get corrupted
                    #if the process is terminated during the writing of the new result
                    os.replace('new_resulting_architecture.json', 'resulting_architecture.json')
                _c = _c + 1
            if max_val_acc_increment : 
                with open('resulting_architecture.json', 'r') as fp :
                    resulting_architecture = json.load(fp)
                k = resulting_architecture['k']
                c = resulting_architecture['c']
            else :
                gamma = 1
            beta = beta + gamma
            _k = k + int(np.floor(2**-beta*k))
   
    def search(self) :
        start_time = datetime.datetime.now()

        if os.path.isfile("resulting_architecture.json") :
            os.remove("resulting_architecture.json")
        p = Process(target=self.search_process)
        p.start()
        p.join(timeout = min(int(self.energy_budget / self.peak_power_consumption), int(self.time_budget)))
        
        if None == p.exitcode :
            p.terminate()
            p.join()
            print("\n\n\n\n\nProcess Terminated. Cause: resource depletion.")
        
        if os.path.isfile("resulting_architecture.json") :
            if os.path.isfile("new_resulting_architecture.json") :
                if os.path.getmtime("new_resulting_architecture.json") > os.path.getmtime("resulting_architecture.json") :
                    os.replace('new_resulting_architecture.json', 'resulting_architecture.json')
            with open('resulting_architecture.json', 'r') as fp :
                resulting_architecture = json.load(fp)
            print("\n\n\n\n") if None != p.exitcode else None 
            print(f"Resulting architecture: (k: {resulting_architecture['k']}, c: {resulting_architecture['c']}) \n\n\n\n\n")
        else : 
            print("No feasible solution found.\n\n\n\n\n")
 
        print(f"\nElapsed time (search): {datetime.datetime.now() - start_time}\n\n\n\n")

    def train_resulting_architecture_process(self, batch_size, learning_rate, epochs) :
        with open('resulting_architecture.json', 'r') as fp :
            resulting_architecture = json.load(fp)
        print(f"{resulting_architecture['k']}, {resulting_architecture['c']}")
        
        train_ds, val_ds = self.load_training_and_validation_sets(batch_size, cache=self.cache, use_final_split=True)

        #quantization aware training
        model = self.model(resulting_architecture['k'], resulting_architecture['c'])[0]
        #model = tfmot.quantization.keras.quantize_model(model)
        self.compile_model(model, learning_rate)

        max_val_acc = 0
        for i in range(epochs) :
            hist = model.fit(train_ds, epochs=1, validation_data=val_ds, validation_freq=1)
            if hist.history['val_accuracy'][0] > max_val_acc :
                max_val_acc = hist.history['val_accuracy'][0]
                model.save("resulting_model.h5")

        model = tf.keras.models.load_model("resulting_model.h5")
        
        #full integer quantization
        #(quantization aware training returns a model 
        #using float32 for the first and the last layers
        #and int8 for the middle layers, when converted to tflite)
        self.quantize_model(model, "resulting_model.tflite", train_ds)


    def train_resulting_architecture(self, batch_size, learning_rate, epochs) : 
        start_time = datetime.datetime.now()
        p = Process(target=self.train_resulting_architecture_process, args=((batch_size, learning_rate, epochs,)))
        p.start()
        p.join()
        print(f"\nElapsed time (training): {datetime.datetime.now() - start_time}\n\n\n\n")
    
    def test_tflite_model_process(self, q, path_to_test_set=None, x=None, y=None, path_to_tflite_model=None) :
        if not path_to_test_set==None :
            color_mode = self.get_color_mode()

            test_ds = tf.keras.utils.image_dataset_from_directory(
                directory= path_to_test_set,
                labels='inferred',
                label_mode='categorical',
                color_mode=color_mode,
                batch_size=1,
                image_size=self.input_shape[0:2],
                shuffle=True,
                seed=11,
            )
        else :
            test_ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(1)
    
        interpreter = tf.lite.Interpreter("resulting_model.tflite" if None == path_to_tflite_model else path_to_tflite_model)
        interpreter.allocate_tensors()

        output = interpreter.get_output_details()[0]  # Model has single output.
        input = interpreter.get_input_details()[0]  # Model has single input.

        correct = 0
        wrong = 0

        for image, label in test_ds :
            # Check if the input type is quantized, then rescale input data to uint8
            if input['dtype'] == tf.uint8:
                input_scale, input_zero_point = input["quantization"]
                image = image / input_scale + input_zero_point
            input_data = tf.dtypes.cast(image, tf.uint8)
            interpreter.set_tensor(input['index'], input_data)
            interpreter.invoke()
            if label.numpy().argmax() == interpreter.get_tensor(output['index']).argmax() :
                correct = correct + 1
            else :
                wrong = wrong + 1
        print(f"\n\nTflite model test accuracy: {correct/(correct+wrong)}\n\n")
        q.put(correct/(correct+wrong))
        
    def test_tflite_model(self, path_to_test_set=None, x=None, y=None, path_to_tflite_model=None) :
        q = Queue()
        p = Process(target=self.test_tflite_model_process, args=((q, path_to_test_set, x, y, path_to_tflite_model,)))
        p.start()
        p.join()
        return q.get()