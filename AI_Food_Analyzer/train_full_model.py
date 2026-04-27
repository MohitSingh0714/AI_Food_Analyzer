
"""train_full_model.py - Train a MobileNetV2 model on a full dataset like Food-101.
Requires tensorflow and a prepared dataset directory.
"""
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.models import Model
import os

DATASET_DIR = 'dataset'  # set this to your dataset path
IMG_SIZE = (224,224)
BATCH_SIZE = 32
EPOCHS = 10

train_datagen = ImageDataGenerator(rescale=1./255,
                                   rotation_range=20,
                                   width_shift_range=0.1,
                                   height_shift_range=0.1,
                                   horizontal_flip=True)
val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(os.path.join(DATASET_DIR,'train'),
                                              target_size=IMG_SIZE,
                                              batch_size=BATCH_SIZE)
val_gen = val_datagen.flow_from_directory(os.path.join(DATASET_DIR,'val'),
                                          target_size=IMG_SIZE,
                                          batch_size=BATCH_SIZE)

base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=IMG_SIZE+(3,))
x = base_model.output
x = GlobalAveragePooling2D()(x)
preds = Dense(train_gen.num_classes, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=preds)

# freeze base
for layer in base_model.layers:
    layer.trainable = False

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)

model.save('model/food_model_full.h5')
print('Saved model to model/food_model_full.h5')
