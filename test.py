import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

#Kaydedilen modeli yükle
model = tf.keras.models.load_model("xray_pneumonia_vgg16_finetuned.h5")

img_path = "chest_xray/chest_xray/test/NORMAL/IM-0007-0001.jpeg"
img = image.load_img(img_path, target_size=(224, 224))
x = image.img_to_array(img) / 255.0
x = np.expand_dims(x, axis=0)

prediction = model.predict(x)
print("Sonuç:", "PNEUMONIA (Hasta)" if prediction[0][0] > 0.5 else "NORMAL (Sağlıklı)")
