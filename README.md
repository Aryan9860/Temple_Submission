# WiFi CSI and Indoor Localization

## Why I enjoyed this challenge

I found this task genuinely exciting because WiFi CSI is not just another wireless communication metric. 

Coincidentally, I have also been looking into WiFi CSI for the past few months for things like breathing/pulse detection and posture tracking using Xaio ESP32 C6, so this topic was already interesting to me. The idea that normal WiFi signals can be used for sensing people, motion, rooms, and possibly drone navigation is honestly very cool.

---
## What is WiFi CSI?

CSI stands for Channel State Information.

In simple words:

* RSSI gives one rough signal strength number.
* CSI gives much more detailed information.
* CSI contains per-subcarrier signal information.
* This makes CSI more useful for indoor sensing and localization.

Indoor WiFi signals do not travel in only one straight path. They reflect from walls, doors, furniture, humans, and other objects. So the receiver gets a mixture of many signal paths. CSI captures this channel behavior more finely than RSSI.

---

## Papers I looked at

### 1. SpotFi

SpotFi tries to localize a device using normal WiFi infrastructure. The interesting part is that it does not require special new hardware. It uses information already exposed by WiFi chips.

My understanding:

* It estimates the direction from which WiFi signal paths arrive.
* This is called Angle of Arrival, or AoA.
* It also tries to identify the direct path from the reflected paths.
* This is hard indoors because multipath is everywhere.

SpotFi was able to work with commodity WiFi and reported decimeter-level localization accuracy in indoor environments.

What I liked:
* It uses the physical meaning of the signal.
* It does not just blindly classify data.
* It tries to separate useful signal paths from reflected paths.

Where I think it can break:
* It depends strongly on stable antennas and stable geometry.
* A drone is constantly rotating and vibrating.
* So AoA estimation may become unstable unless drone orientation is also known.

---

### 2. DeepFi

DeepFi uses CSI for indoor fingerprinting.

My simple understanding:
* First, collect CSI at known indoor locations.
* Train a deep model using those CSI patterns.
* Later, when a new CSI sample comes, the model predicts the location.

DeepFi has an offline training phase and an online localization phase. In the offline phase, it learns CSI fingerprints, and in the online phase, it estimates the location from new CSI data.

What I liked:

* This is very intuitive.
* Each location has a CSI “signature.”
* A model can learn that signature.

Where I think it can break:
* It needs training data from the same environment.
* If furniture, people, or antenna orientation changes, the CSI fingerprint can change.
* For a drone, this becomes even harder because the receiver is not static.

---

### 3. WiFi CSI Sensing Survey by Ma et al.

This survey gave me the bigger picture.

It explains that CSI is being used for many sensing tasks, not just localization. For example:
* detection
* recognition
* estimation
* human activity sensing
* environment sensing

The survey also points out important challenges like robustness, generalization, privacy/security, and coexistence of WiFi sensing with normal WiFi communication. It also mentions sensor fusion and multi-device cooperation as future directions.

This made sense to me because CSI is powerful, but it is also very environment-dependent.

---

## What makes sense to me

The most convincing idea is :

Indoor locations create different multipath patterns, and CSI can capture those patterns.

So even if we do not know the exact physics of every reflection, a machine learning model can still learn useful patterns from CSI.

This is why CSI works well for fingerprinting style indoor localization.

This is similar to image classification in a very basic way, except here the “image” is the CSI amplitude pattern.

---

## What I tried in code

For the coding part, I used the downloaded CSI amplitude dataset (WIFI-ARIL).

Each CSI sample has shape: 52 x 192


For each sample, I extracted only basic features:
* mean
* standard deviation
* minimum
* maximum
* median
* energy

I compared 3 classifiers:
* KNN
* SVM
* Random Forest


I also kept XGBoost optional in the code, because it is a stronger tabular model, but the main comparison is already complete with the 3 simple classifiers.

---

## Results

My current results were:

| Classifier    | Accuracy |
| ------------- | -------: |
| KNN           |   0.7986 |
| SVM           |   0.8453 |
| Random Forest |   0.8058 |


This was better than I expected because I used only 6 very simple features.

---

## Why SVM probably worked best

I think SVM worked best because:
* the dataset is not very large
* the feature vector is very small
* the classes are probably not linearly separable
* SVM with RBF kernel can draw nonlinear boundaries
* CSI features from nearby locations may overlap, so a curved boundary helps

KNN is simple but can be sensitive to local noise.

Random Forest is strong, but with only 6 global features, it may not capture the smooth boundary between locations as well as SVM.

---

## Plots generated

The code generates:

* feature correlation heatmap
* feature pairplot
* model accuracy comparison
* confusion matrix
* t-SNE visualization

The t-SNE plot is useful because it gives a visual idea of whether CSI samples from the same location are forming clusters.

---

## Where this breaks for a moving drone

Most CSI datasets are collected using a mostly static setup. A drone is very different.

When CSI is collected on a drone:
* the antenna position keeps changing
* the antenna orientation keeps changing
* the drone vibrates
* the drone tilts while moving
* propellers may introduce extra disturbance
* multipath changes continuously
* there may be Doppler shift due to motion
* CSI becomes time-varying, not a stable fingerprint

So a model trained on static CSI may not work directly on a drone.

For example, the same room location may give different CSI values if the drone is tilted by a few degrees or moving forward quickly.

---

## How I think this can be solved

### 1. Gimble mounted CSI reciver + Use IMU
One possible solution is to mount the CSI receiver/antenna on a small gimbal.

A gimbal can help keep the receiver more stable even when the drone body is vibrating or tilting. This may not completely solve the problem, but it can reduce some part of the noise caused by vibration and sudden orientation changes.

Along with this, IMU data can also be used.

The IMU gives information about:

* tilt
* rotation
* acceleration
* vibration
* motion direction

So the CSI model does not have to blindly trust the WiFi signal. It can also know how the drone was moving when the CSI was captured.

### 2. Train with moving-drone data

Another solution is to collect CSI while the drone is actually moving.
Instead of training only on static CSI, the dataset should include:

* hovering
* slow motion
* fast motion
* turning
* tilting
* different heights

Then the model can learn realistic drone CSI patterns instead of only static receiver patterns.

---

## Final thoughts

CSI is exciting because it gives WiFi a sensing ability.

It is not perfect, and it is very sensitive to environment and motion, but that is also what makes it interesting. For static indoor localization, even basic CSI features worked surprisingly well in my small experiment.

For drone navigation, I do not think CSI alone is enough. But CSI combined with IMU and maybe LiDAR could become very useful, especially in places where GPS does not work and cameras struggle due to darkness, dust, or poor visibility.

So my main takeaway is:
CSI can provide useful indoor location information, but for a drone it should be used with motion sensors, not alone.
