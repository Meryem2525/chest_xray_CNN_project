import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt


train_dir = "chest_xray/train"
val_dir = "chest_xray/val"

#görüntüy eşit bir şekilde düzenliyoruz
img_height, img_width = 224, 224
batch_size = 16

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    shear_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary'
)

# önceden eğitilmiş VGG16 modeli
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(img_height, img_width, 3))

#İlk aşama katmanları dondurulmuş halde
for layer in base_model.layers:
    layer.trainable = False

#Yeni katmanlar ekle
model = models.Sequential([
    base_model,
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

#modeli derle
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
              loss='binary_crossentropy',
              metrics=['accuracy'])

#İlk eğitim
history1 = model.fit(
    train_generator,
    epochs=5,
    validation_data=val_generator
)

#model kaydet
model.save("xray_pneumonia_vgg16_stage1.h5")
print("✅ Stage 1 modeli kaydedildi: xray_pneumonia_vgg16_stage1.h5")

#son 10 konvolüsyon katmanını aç (fine-tuning)
for layer in base_model.layers[-10:]:
    layer.trainable = True

# Modeli yeniden derle 
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Fine-tuning 
history2 = model.fit(
    train_generator,
    epochs=5,
    validation_data=val_generator
)

model.save("xray_pneumonia_vgg16_finetuned.h5")
print("✅ Fine-tune edilmiş model kaydedildi: xray_pneumonia_vgg16_finetuned.h5")

plt.plot(history1.history['accuracy'] + history2.history['accuracy'], label='Eğitim Doğruluğu')
plt.plot(history1.history['val_accuracy'] + history2.history['val_accuracy'], label='Doğrulama Doğruluğu')
plt.legend()
plt.show()
