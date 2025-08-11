# Enhancing CNN-18-GRU Speech Emotion Recognition with Temporal Attention

## 1. Overview
This repository contains replication and extension work of the IEEE ICMLA 2022 paper:  
> *CNN-n-GRU: End-to-end speech emotion recognition from raw waveform signal using CNNs and gated recurrent unit networks*  
Alaa Nfissi et al.

The original paper’s best model (CNN-18-GRU) achieved 99.2% accuracy on TESS.  
When reproduced with the provided GitHub code and paper’s parameters, baseline accuracy was **93.36%**.  
We contribute an **Attention-enhanced CNN-18-GRU** that improves accuracy to **94.53%** and F1-score to **94.84%**, resolving known confusion issues in the “surprise” and “fear” classes.

---

## 2. Contributions
- **Baseline Replication**: Ran the original CNN-18-GRU architecture using the authors’ parameters on TESS dataset. Obtained **93.36%** test accuracy.
- **SincNet Experiment**: Replaced first Conv1D layer with SincNet filter layer (as suggested in paper’s future work). Achieved **92%** accuracy — lower than baseline, so not adopted.
- **Attention Mechanism Addition**: Added a temporal attention layer after GRU outputs, enabling the model to focus on emotionally salient frames in the speech signal.
    - Accuracy improved from **93.36% → 94.53%**.
    - “Surprise” achieved **100% precision and recall**, fixing a known weakness from the paper.

---

## 3. Why Attention Helps
The original CNN-18-GRU aggregates temporal information uniformly, potentially diluting critical emotional cues across frames.  
Attention allows the model to **assign higher weights to emotionally informative frames**, boosting recognition in classes with subtle prosodic differences (“surprise” vs. “disgust”).

---

## 4. Experimental Setup
- Dataset: [TESS](https://tspace.library.utoronto.ca/handle/1807/24487) (7 emotion classes, balanced)
- Sampling Rate: 16kHz
- Split: 80% train / 10% validation / 10% test
- Optimizer: Adam
- Epochs: 100
- Batch Size: 32
- Learning Rate: 0.001
- Hidden Dim (GRU): 128
- Num Layers (GRU): 2
- Dropout: 0.0

---

## 5. Results

| Model                        | Test Accuracy | Macro F1  | Notable Changes                  |
|------------------------------|--------------|----------|-----------------------------------|
| CNN-18-GRU (Baseline)        | 93.36%       | ~93%     | Misclassifies “surprise” as “disgust” |
| CNN-18-GRU + SincNet         | 92.00%       | ~91%     | Lower accuracy than baseline      |
| CNN-18-GRU + Attention (Ours)| **94.53%**   | **94.84%** | Fixes “surprise” confusion, boosts “fear” recall |

**Class-wise improvements with Attention:**
- “Surprise”: Baseline confusion → **100% precision & recall**
- Small trade-off: “Disgust” recall dropped slightly

---

## 6. How to Run
```bash
# Train 
python main.py --model cnn18gru --epochs 100 --batch_size 32 --lr 0.001 --wd 1e-5 --hidden_dim 128 --num_layers 2 --dropout 0.0 --train

# Test
python main.py --model cnn18gru --batch_size 32 --hidden_dim 128 --num_layers 2 --dropout 0.0 --test

