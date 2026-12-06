# LinkedIn Video Script (about 4.5 minutes)

Replace **[bracketed]** parts with YOUR real results from `results/model_comparison.csv`. Do not say numbers you have not seen.

---

**1. Introduction (15 s)**
Hi, I'm **[your name]**. For my CodeAlpha Machine Learning internship, Task 2, I built a Speech Emotion Recognition system: you upload a short voice recording and it predicts the emotion.

**2. What is Speech Emotion Recognition? (20 s)**
It means predicting emotion from how someone speaks, such as pitch, loudness and voice quality, not from the words. Think of how you can tell someone is angry or sad just from their tone.

**3. Objective (15 s)**
My goal was to build and fairly compare three models, then put the best one into a web app that anyone can use.

**4. Dataset and why RAVDESS (25 s)**
I used RAVDESS, a public dataset with 1,440 speech recordings from 24 professional actors, in eight emotions: neutral, calm, happy, sad, angry, fearful, disgust and surprised. I chose it because it's well documented, cleanly recorded, and the emotion label is stored right in the file name. The limitation is that the emotions are acted, in a studio.

**5. Preprocessing (30 s)**
Every recording is converted to mono at 22,050 samples per second, silence is trimmed, volume is normalised, and each clip is made exactly three seconds. The same code is used for training and in the app, so predictions are consistent. I also split the data by actor: 16 for training, 4 for validation and 4 for testing. That way the test is on voices the model never heard.

**6. MFCC and features (30 s)**
From each clip I extract MFCCs, which summarise the shape of the sound spectrum the way human hearing works. I also use chroma, the Mel spectrogram, spectral contrast, zero-crossing rate and energy. For the classic models I take the average and spread of each feature over time, giving a fixed list of 378 numbers.

**7. Models (30 s)**
I trained a Random Forest, which is many decision trees voting, and a Support Vector Machine with feature scaling. The third is a Convolutional Neural Network that looks at the Mel spectrogram like an image.

**8. CNN architecture (25 s)**
The CNN has three blocks of convolution, batch normalisation, ReLU, pooling and dropout, then a dense layer and a softmax output that gives a probability for each emotion. It uses early stopping, so training stops when the validation loss stops improving. That helps against overfitting.

**9. Training and selection (20 s)**
I chose the best model using macro-F1 on the validation speakers, and only then looked at the test speakers. I didn't assume the CNN would win.

**10. Evaluation (30 s)**
I used accuracy, and macro precision, recall and F1, because the classes are slightly imbalanced: neutral has fewer recordings. My selected model was **[model]** with test accuracy **[value]** and macro-F1 **[value]**. The confusion matrix shows that **[emotions]** get mixed up most. With only four test speakers, these numbers are rough.

**11. App demo (35 s)**
*(Screen-share.)* The Streamlit app has a home dashboard, an upload page, a prediction page, audio visualisation and a model performance page. I'll upload a recording... you can see the player, the duration, the sample rate and the waveform. I click PREDICT EMOTION.

**12. Prediction (20 s)**
The result is **[EMOTION]**, with estimated probabilities for each class. These are the model's estimates, not a measurement of how the person really feels. The visualisation page shows the Mel spectrogram and MFCCs the model used.

**13. What I learned (25 s)**
I learned audio processing with Librosa, why splitting by speaker avoids data leakage, why accuracy alone can mislead, and how to turn a model into an app.

**14. Conclusion (15 s)**
This is an educational demonstration, not a reliable emotion detector, and it shouldn't be used for important decisions about people. Thank you CodeAlpha. The code is on my GitHub, linked below.
